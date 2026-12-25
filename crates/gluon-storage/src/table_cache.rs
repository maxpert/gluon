//! Counters of the table cache, which bounds the open table files and the
//! memory for table metadata.
//!
//! A store keeps at most
//! [`Options::max_open_files`](crate::Options::max_open_files) table files open.
//! It holds the filters and indexes of its tables within the metadata share of
//! the memory budget ([`crate::budget`]), and a loaded table is in one of two
//! forms:
//!
//! - **Full:** its filter and index are in memory.
//! - **Shell:** only its footer and the top page of its index are. A read
//!   fetches the other index and filter pages one at a time, through the block
//!   cache.
//!
//! A table that fits the share is loaded Full. When room runs out, the least
//! recently used tables become shells, and then shells are dropped. While memory
//! that cannot be freed takes the whole share, shells of up to an eighth of it
//! are kept all the same: dropping them would not help. Some tables
//! are **pinned**: they stay Full. Those are the tables of L0, and tables loaded
//! while the share still had plenty of room.
//!
//! [`TableCacheStats`] says how many tables have each form. A large number of
//! shells means that the metadata does not fit, and that a larger
//! [`Options::memory_budget`](crate::Options::memory_budget) would save reads.

// Implementation notes: bounded open table files and paged table metadata.
//
// # Identity and contents
//
// A version holds one `TableHandle` per table: what the manifest
// records (number, key range, size, seqs, entries, nonce and origin) and
// a slot for the table's contents, a `LoadedTable` (an open
// table v2, `Table2`: its filter and index pages, index level 0 and the
// fence), loaded on first use through [`Fs`] (the footer page, then the
// filter and index pages: 2 reads) and dropped when the cache evicts it.
// A table has one handle for the life of the store session (an L0 table
// two, below): versions share it by `Arc`.
//
// A loaded table reads its pages through the block cache (4 KiB pages
// keyed by table, logical page and class; `cache.rs`), and only on a
// block-cache miss through its file, which sits in a slot of its own
// (`FileSlot`): opened on demand, closed when the cache evicts it.
//
// # Two bounds
//
// - **Descriptors (hard).** At most `max_open_files` table files are open
//   at any instant: the count `TableCache::files` covers every open
//   table file and every open in progress, and an open first reserves its
//   place. If the bound is reached, the least recently used idle,
//   unpinned file is closed *before* the new one opens; if every unpinned
//   open file is in use by a read, the opener waits until a read ends
//   (`TableCache::read_done` wakes it). A file is in use only while a
//   block read (or a table load) runs through it, never while the reader
//   waits for anything, and at most half the places are pinned, so a
//   waiter always gets a place: no read ever fails or exceeds the bound
//   for want of a descriptor.
// - **Metadata bytes (soft).** Every loaded table is charged to the metadata
//   share (`LoadedTable::metadata_bytes`). (a table v2 builder charges
//   everything it buffers, the index entries and filter hashes included, to
//   the background share.) Every charge that grows goes through
//   `MetaCharge::set`, which first evicts the least recently used unpinned
//   table until the growth fits the share, under the cache lock, so
//   `metadata.live` never passes the limit while evicting could bring it back
//   within. Two exceptions:
//   - a flushed memtable that only calls in progress hold is charged with no
//     eviction (`ReaderCharge::set_passing`), so `live` may pass the limit by
//     its bytes until they, and its flush, let go of it;
//   - **the shells' part**, an eighth of the limit (`SHELL_PART`). Let `U` be
//     the bytes no eviction frees: pinned tables, tables still loading, what
//     readers hold. While `U` alone passes the limit, evicting every shell
//     would not bring `live` back, and the next gets would load them again.
//     So shells (with their dictionaries) are then evicted only down to their
//     part. Each growth checks this before it adds its own bytes, so `live`
//     less pending bytes is at most `U` + limit/8 + one shell or dictionary for
//     each thread that just loaded one. While `U` fits the limit, a growth
//     evicts shells to hold the limit, whatever they take. When `U` falls back
//     within it (a version pin is dropped), nothing is evicted at once: the next
//     growth that does not fit, or the next L0 table, does it.
//   Pinned tables (below) are never evicted. A table a read or compaction
//   holds by `Arc` is evicted only when no idle one is left: it leaves its
//   slot, and its bytes stay live (and `over` set) until its last holder drops
//   it, which frees them with no further eviction. If pinned and held tables
//   alone pass the share, `memory_usage().over` says so and nothing fails.
//
// # Two forms
//
// A loaded table is **Full** (its filter and index pages, index level 0
// decoded and the fence) or a **shell** (its footer and its root index
// page; its index and filter pages are read one at a time through the
// block cache, at the `Meta` priority). Every load first reads the
// table's last two pages (one 8 KiB read), then:
//
// - **F1:** an L0 table loads Full (and pinned). Any other loads Full only
//   if `full_estimate` fits the share's free room now with no eviction,
//   leaving room for every table the cache has a handle for but has never
//   loaded to load as a shell (so that an open, which makes every handle
//   first, never demotes a table it just loaded Full); else it loads as a
//   shell, with no further read. Once the region is read, the table stays Full
//   only if its exact charge fits the same way; else it becomes a shell at
//   once. A table just written (`TableCache::register`) has its whole region
//   read and verified whatever its form.
// - **F2:** a get on a shell promotes it afterwards (one region read, on
//   the reading thread) when its Full charge fits the free room (its own
//   shell charge counted as free) with `limit / 16` left over and no
//   other promotion is in flight; the Full form is installed only if its
//   exact charge fits so too. A promotion makes room only out of replaced
//   tables ("Replaced tables" below); a failed one is counted
//   (`promote_failures`) and not retried. A scan never promotes.
// - **F3:** room is made by demoting the least recently used unpinned
//   Full table to a shell (built from it, no I/O), idle ones first; only
//   when none is left is a shell evicted, idle ones first, and none
//   within the shells' part while that cannot help ("Two bounds" above). Both
//   questions are answered from counters, with no walk of the ring.
// - **F4:** a pinned table is Full and is never demoted.
//
// # Pinned tables
//
// A table is pinned when it loads if it is in L0 (its metadata is loaded
// at flush or open and kept until a compaction removes it), or if the
// metadata share's live bytes, the new table's included, leave room for the
// shells' part (`SHELL_PART`) and are at most either
// - a quarter of the limit (`PIN_FRACTION`), with room left for L0 at its
//   compaction trigger (`l0_reserve` file bytes), or
// - the limit less a reserve: the metadata that L0, flushes and an L0
//   compaction may still load (`pin_reserve` file bytes).
// The metadata of those file bytes is estimated at the new table's metadata per
// file byte.
//
// A pinned table stays loaded until its handle drops (for an L0 table: a
// compaction removed it from the current version) and is read through a
// `OnceLock` with no reference count and no reference bit. Pinned bytes are part of `live` at every pin, so
// non-L0 pinned tables never take the reserve or, when the reserve is
// larger, more than a quarter of the share: the rest stays for L0,
// builders and evictable tables. L0's tables must stay and pins are never undone,
// so a pin that left no room for L0 would have L0 push out the shells, to be
// loaded again by the next gets. (Only L0 past its trigger, or tables with more
// metadata per byte than the estimate, can still do that.) A store whose
// metadata fits the share less the reserve and the shells' part pins every
// table; a larger one pins what loaded first and pages the rest. (a get through an unpinned
// table's `ArcSwap` guard costs about 85 instructions more, and about 2% of a
// cached get's time, `tests/table_cache_pin_bench.rs`. A reserve without the
// compaction's outputs let `live` pass the share in `table_cache_metadata`'s
// `Threads` run.)
//
// # Two handles for an L0 table
//
// An iterator names its version's tables until it drops, long after a
// compaction replaced them. If it kept them pinned, a few idle iterators would
// fill the share. A pin cannot be taken back while a get may be reading through
// it, so an L0 table has two handles:
// - the **pinning** one, in the versions gets and compactions read. It pins the
//   table as it loads. A table keeps it when it moves down a level;
// - the **unpinned** one ([`TableHandle::unpinned`]), in the versions iterators
//   read (`Version::for_iters`). It has the slot, and the pinning one holds it,
//   so it is always the last to go: a deletion waits for it.
// When the last super version with the table goes, the pinning handle drops and
// the table enters the ring, to be demoted or evicted as any other
// (`TableCache::unpin`). An iterator that comes back to it loads it again, never
// pinned; from its first seek until it drops, its merge holds what it loaded of
// every L0 table.
// The tables pinned below L0 have one handle, and an old iterator keeps them
// pinned: the room rules above bound them.
//
// # Replaced tables
//
// A table that only old iterators still name is known to be replaced
// (`Flags::current` is false) once its pinning handle drops or, for a table with
// one handle, once its compaction defers its deletion (`DeferredTables::push`).
// No get reads it any more. Left Full it could fill the share, and the current
// tables would stay shells for as long as the iterators live. So a get on a
// current table's shell that does not fit may demote replaced tables, only ones
// that are not pinned and that nobody holds, and only if together they free
// enough (`TableCache::make_way`).
//
// Tables cannot push each other out in turn: only a current table's shell
// demotes, and only replaced tables are demoted; a table never becomes current
// again. A demoted one stays a shell when its iterator reads it (a scan never
// promotes). It loads Full again only after its shell was evicted, and only into
// free room. It is not pinned then, so it can give the room back.
//
// The walk of the ring takes the cache lock, so `TableCache::replaced_idle`
// remembers what the last one found, and a get compares that first (one load, on
// a shell that does not fit). After a walk that did not find enough there is no
// other, until a table is replaced or a replaced one loads Full, or a shell needs
// no more than what was found. A table that an iterator lets go of without
// dropping is therefore found only at the next of these.
//
// Eviction is CLOCK (second chance): an access sets the table's (or the
// file's) reference bit with a relaxed store, only if clear; the hand
// clears a set bit and passes, and evicts the first entry whose bit is
// clear and that nobody holds. L0 files are evictable (their metadata is
// not).
//
// # Pinned files
//
// Likewise a table file is pinned open when it opens while fewer than
// half of `max_open_files` are pinned: it is never evicted, closes only
// when its table's metadata is evicted or the table removed, and a block
// read goes through it with no guard and no wake check. The other half of
// the places always rotates, so an opener waits only for reads in
// progress (`max_open_files` is at least 4). With the derived bound
// (64 to 65,536) a store of fewer than half that many tables keeps every
// file open, as RocksDB does with `max_open_files = -1`.
//
// # The hot path
//
// A point read pins the super version (one `ArcSwap` load), then per probed
// table reads the handle's pin (one load). An unpinned table is read through
// the handle's slot instead (one `ArcSwap` load, no lock, no shared reference
// count while a per-thread debt slot is free), setting its reference bit if
// clear. A block-cache hit never touches the file; a miss reads through the
// file slot's `ArcSwap` guard, with no reference count either. Only a table or
// a file not open takes the cache lock.
//
// # Deleting tables
//
// A compaction deletes its inputs only after the manifest edit that drops
// them is synced (unchanged), and only once no reader holds them: no
// version and no read holds a handle of theirs. A reader of an older
// version (a scan, a get that pinned the version before the install)
// holds the handles through that version, so the files it may still have
// to reopen stay on disk until it is done; the descriptor bound can close
// their files meanwhile. A table is closed when its handle and the last
// read holding it are gone, and only then deleted.
//
// Long-lived read pins: a reader may hold a version across calls (a `DbIter`,
// or the `VersionPin` test seam), so compaction must not wait for readers
// while one lives.
//
// - **No long-lived pin live** (the store counts them): the compaction
//   waits for its inputs' handles to drop
//   (`TableCache::wait_unreferenced`), then deletes
//   them. Transient readers never wait for a compaction, so the wait ends.
//   It also ends when the store is poisoned or shuts down: the compaction then
//   leaves its inputs on disk, and the next open deletes them, since the
//   synced edit names them in a `RemoveTable` (rule (a)).
// - **A long-lived pin live when the wait starts, or taken during it**:
//   the compaction stops waiting and hands its inputs (their numbers and
//   `Weak` handles) to the store's `DeferredTables`, then returns. The
//   wait's stop condition reads the pin count under the cache lock, and
//   a new pin wakes the cache's waiters while a thread waits, so no
//   wakeup is lost.
// - **The purge** (`Core::purge`) takes out every deferred compaction's
//   inputs once none of their handles is alive
//   (`DeferredTables::take_unreferenced`) and deletes them exactly as a
//   compaction does: their cached pages erased, the files removed oldest
//   data first with a directory sync after each group (`Core::delete_tables`),
//   then the manifest told they are gone (`ManifestWriter::tables_deleted`;
//   until then every roll carries their proof). It runs at the end of every
//   flush and compaction, in `run_background_once`, on the compaction worker
//   (`Threads`, below), and in `close`. Dropping a pin does no I/O. A poisoned
//   store purges nothing, and a crash or a `Drop` without `close` leaves the
//   deferred inputs to the next open (rule (a)).
// - **No pin left, but a call in progress still holds an input** (a get; the
//   flush that wrote the input, until it returns): that purge takes nothing.
//   In `Threads` the compaction worker is asked to purge when a pin drops, and
//   by a compaction that deferred and then finds no pin live
//   (`Core::request_purge`). It waits first, as in the first case
//   (`Core::purge_released`), so the inputs go when the call ends, with no
//   later step. The wait stops when a pin is taken (whose drop asks again), on
//   poison and at shutdown. The worker runs no compaction while it waits, but
//   holds no claim, so other threads can. `Inline` and `Manual` have no worker:
//   the inputs go at the next of the purges above.
//
// With no long-lived pin ever live, the deferred list stays empty and a
// compaction's waits, deletions and order of `Fs` calls do not change.
//
// # Locks
//
// The cache lock is a leaf of the engine's lock order: it is taken under
// the writer mutex or the state lock (a dropped version drops handles),
// and no engine lock is taken under it. No I/O runs under it. Drops that
// may run under it (an evicted table, file or handle) never take it again:
// a thread-local mark says which cache's lock the thread holds
// (`TableCache::wake`).

use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use arc_swap::ArcSwapOption;

use crate::budget::{self, Charge, Ledger};
use crate::compaction::build_path;
use crate::error::{Error, Result};
use crate::fs::{BlockBuf, Fs, ReadableFile};
use crate::key::{Kind, Seq};
use crate::manifest::TableMeta;
use crate::page::{Canary, planted};
use crate::range_del::FragList;
use crate::table::table_path;
use crate::table2::{MetaPageStats, ObjectIdentity, PAGE_SIZE, Table2, Table2Cache, ValueKind};

/// Tables loaded while the metadata share's live bytes are at most
/// `limit / PIN_FRACTION` are pinned (see "Pinned tables" in the notes
/// at the top).
const PIN_FRACTION: u64 = 4;

/// The shells' part of the metadata share is `limit / SHELL_PART`: pins leave
/// it free, and shells within it stay while evicting them could not bring the
/// share within its limit (see "Two bounds" in the notes at the top).
const SHELL_PART: u64 = 8;

/// F2: a shell is promoted only when its Full charge fits the share's free
/// room with `limit / PROMOTION_MARGIN` left over.
const PROMOTION_MARGIN: u64 = 16;

/// F2's bound on `live + wanted` for a promotion of a shell charged
/// `shell` bytes, at a share of `limit`: the margin left after the shell's
/// charge is replaced (`limit − limit/16 + shell`), and never past the
/// limit while both are charged, as they are while the region is read
/// (`TableCache::promotion_fits`).
fn promotion_limit(limit: u64, shell: u64) -> u64 {
    (limit - limit / PROMOTION_MARGIN)
        .saturating_add(shell)
        .min(limit)
}

/// The counters and gauges of the two forms.
#[derive(Debug, Default)]
struct FormStats {
    full: AtomicU64,
    shells: AtomicU64,
    full_loads: AtomicU64,
    region_bytes: AtomicU64,
    shell_loads: AtomicU64,
    promotions: AtomicU64,
    demotions: AtomicU64,
    shell_evictions: AtomicU64,
    promote_failures: AtomicU64,
}

impl FormStats {
    /// The gauge of `t`'s form.
    fn gauge(&self, t: &LoadedTable) -> &AtomicU64 {
        if t.table.is_shell() {
            &self.shells
        } else {
            &self.full
        }
    }
}

/// The store's promotion in flight (F2): clears the flag when dropped.
struct Promoting<'a>(&'a AtomicBool);

impl Drop for Promoting<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// The file bytes whose metadata a store's table cache keeps out of its
/// pins (see "Pinned tables" in the notes at the top): L0 at its stop trigger;
/// an L0 compaction's inputs from the next level, as many bytes again; its
/// outputs, held until they are installed, as many as all its inputs; the
/// sealed memtables' flushes and one more; and two tables a compaction
/// builds. Each L0 table is taken as a memtable's bytes. An estimate, not
/// a bound: a store past it sets `memory_usage().over`, as with pinned
/// tables alone.
pub(crate) fn pin_reserve(
    memtable_bytes: usize,
    max_imms: usize,
    l0_stop_trigger: usize,
    table_bytes: u64,
) -> u64 {
    let m = u64::try_from(memtable_bytes).unwrap_or(u64::MAX);
    let tables = u64::try_from(l0_stop_trigger)
        .unwrap_or(u64::MAX)
        .saturating_mul(4)
        .saturating_add(u64::try_from(max_imms).unwrap_or(u64::MAX))
        .saturating_add(1);
    tables
        .saturating_mul(m)
        .saturating_add(table_bytes.saturating_mul(2))
}

/// Counters of a store's table cache ([`Db::table_cache_stats`](
/// crate::Db::table_cache_stats)): its open files, and how its tables'
/// metadata is held (see the [module docs](self)). Counters count since the
/// store opened; `open`, `pinned`, `full` and `shells` are gauges. Relaxed
/// atomics: each field is exact, a snapshot of several may be torn under
/// concurrent reads.
///
/// A store whose tables' Full metadata does not fit its metadata share
/// pages it: `shells > 0`, and `meta_page_reads` counts the index and
/// filter pages its reads fetch (see also
/// [`MemoryUsage::metadata_wanted`](crate::budget::MemoryUsage::metadata_wanted)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TableCacheStats {
    /// The effective `max_open_files`: `Options::max_open_files` if set,
    /// else the value derived from `RLIMIT_NOFILE` at open.
    pub max_open_files: u64,
    /// Tables the cache holds open now.
    pub open: u64,
    /// Tables loaded since the store opened, in either form: each load reads
    /// the table's last two pages. A promotion is not a load.
    pub opened: u64,
    /// Tables the cache closed to stay within a bound since the store
    /// opened.
    pub evicted: u64,
    /// Tables pinned now, L0's included (see the [module docs](self)).
    pub pinned: u64,
    /// Tables loaded in the Full form now.
    pub full: u64,
    /// Tables loaded as shells now.
    pub shells: u64,
    /// Reads of a table's whole filter and index, at a first Full load and
    /// at a promotion.
    pub full_loads: u64,
    /// The bytes of those reads.
    pub region_bytes: u64,
    /// Tables loaded as shells (one 8 KiB tail read each).
    pub shell_loads: u64,
    /// Shells promoted to Full.
    pub promotions: u64,
    /// Full tables demoted to shells.
    pub demotions: u64,
    /// Shells evicted.
    pub shell_evictions: u64,
    /// Index and filter pages read from a table file on a block cache miss.
    pub meta_page_reads: u64,
    /// Index and filter pages found in the block cache.
    pub meta_page_hits: u64,
    /// Promotions whose read or verification failed (the table stays a shell,
    /// marked not to retry).
    pub promote_failures: u64,
}

/// The form a loaded table takes (A).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableForm {
    /// The filter pages, index level 0 decoded and the fence.
    Full,
    /// The footer, the cutoffs, the seed and the root index page.
    Shell,
}

/// One loaded table's metadata charge (tests).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableCharge {
    /// The table's file number.
    pub number: u64,
    pub form: TableForm,
    /// Its charge to the metadata share now.
    pub charge: u64,
    /// The charge it would take Full (its charge, when Full).
    pub wanted: u64,
    pub pinned: bool,
}

// ---------------------------------------------------------------------------
// max_open_files

/// The smallest `Options::max_open_files` a store accepts: one file for a read
/// to go through, with room for the flush, the compaction and a second reader.
pub(crate) const MIN_MAX_OPEN_FILES: usize = 4;

/// The derived bound's floor and ceiling.
const DERIVED_MIN: u64 = 64;
const DERIVED_MAX: u64 = 65_536;

/// `max_open_files` derived from a soft `RLIMIT_NOFILE` (`None`:
/// unlimited): half of it, at least 64, at most 65,536.
pub(crate) fn derive_max_open_files(soft: Option<u64>) -> u64 {
    soft.map_or(DERIVED_MAX, |s| (s / 2).clamp(DERIVED_MIN, DERIVED_MAX))
}

/// The effective `max_open_files`: the option if set, else derived from
/// the process's soft limit as it is at open. The limit is only read,
/// never changed. If it cannot be read (no Unix), the floor, 64.
pub(crate) fn max_open_files(option: Option<usize>) -> u64 {
    match option {
        Some(n) => u64::try_from(n).unwrap_or(u64::MAX),
        None => match gluon_sys::nofile_limits() {
            Ok(l) => derive_max_open_files(l.soft),
            Err(_) => DERIVED_MIN,
        },
    }
}

// ---------------------------------------------------------------------------
// Test hook: the global dictionary map's lookups

thread_local! {
    /// [`dict_map_lookups`] of this thread.
    static DICT_MAP_LOOKUPS: Cell<u64> = const { Cell::new(0) };
}

/// Test hook: lookups of a dictionary entry made on this thread so far other
/// than through the table's own handle: one per packed read that found the
/// table's [`TableDicts`] entry not yet made. Each entry is kept in its
/// [`LoadedTable`], so a packed read of a table whose dictionaries are loaded
/// makes none.
#[doc(hidden)]
pub fn dict_map_lookups() -> u64 {
    DICT_MAP_LOOKUPS.with(Cell::get)
}

// ---------------------------------------------------------------------------
// The lock mark

thread_local! {
    /// The address of the table cache whose lock this thread holds, or 0.
    static HOLDING: Cell<usize> = const { Cell::new(0) };
}

/// Marks the thread as holding a cache's lock until dropped.
struct Mark {
    prev: usize,
}

impl Mark {
    fn set(id: usize) -> Mark {
        Mark {
            prev: HOLDING.with(|h| h.replace(id)),
        }
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        HOLDING.with(|h| h.set(self.prev));
    }
}

/// The cache lock, held. The guard unlocks first, then the mark clears;
/// nothing runs in between.
struct Held<'a> {
    rings: MutexGuard<'a, Rings>,
    _mark: Mark,
}

impl Held<'_> {
    /// Puts `h` in the metadata ring, unless it is there.
    fn push_meta(&mut self, h: &Arc<TableHandle>) {
        if !h.own().in_ring.swap(true, Ordering::Relaxed) {
            let Rings {
                meta, meta_swept, ..
            } = &mut *self.rings;
            push_ring(meta, meta_swept, Arc::downgrade(h));
        }
    }
}

/// The eviction orders, under the cache lock.
#[derive(Debug, Default)]
struct Rings {
    /// Tables whose metadata may be evicted (loaded and not pinned, so L0
    /// tables only once replaced), in CLOCK order. Entries whose handle is
    /// gone or not loaded are dropped when the hand reaches them.
    meta: VecDeque<Weak<TableHandle>>,
    /// Ring length after the last sweep of dead entries.
    meta_swept: usize,
    /// Table files open, in CLOCK order.
    files: VecDeque<Weak<FileSlot>>,
    files_swept: usize,
}

/// Appends `w`, sweeping out dead entries once the ring has grown well
/// past its last swept length, so a store with no eviction pressure does
/// not keep an entry for every table it ever loaded.
fn push_ring<T>(ring: &mut VecDeque<Weak<T>>, swept: &mut usize, w: Weak<T>) {
    ring.push_back(w);
    if ring.len() > 2 * *swept + 64 {
        ring.retain(|w| w.strong_count() > 0);
        *swept = ring.len();
    }
}

// ---------------------------------------------------------------------------
// The cache

/// One store's table cache: its descriptor bound, its metadata evictions,
/// and the files and loads in flight. See the notes at the top.
pub(crate) struct TableCache {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    ledger: Arc<Ledger>,
    max_open: u64,
    /// Table files open, or reserved by an open in progress. Raised only
    /// under the lock, after the check against `max_open`; lowered when a
    /// file closes ([`FileToken`]).
    files: AtomicU64,
    opened: AtomicU64,
    evicted: AtomicU64,
    /// Tables pinned now.
    pinned_tables: AtomicU64,
    /// File bytes whose metadata pins leave room for ([`pin_reserve`]);
    /// `u64::MAX` until set: the quarter rule alone.
    pin_reserve: AtomicU64,
    /// File bytes of L0 at its compaction trigger, whose metadata the quarter
    /// rule leaves room for; 0 until set.
    l0_reserve: AtomicU64,

    /// The reader gap `g` its tables' point reads use
    /// (`Options::read_gap_pages`). Live; each table holds this cell and reads
    /// it per operation, and the I/O gate stores the online `g` into it
    /// (`GatedFs::attach_gap`).
    read_gap: Arc<AtomicU8>,
    /// The most pages an ILV table's cold get reads in one read
    /// (`Options::interleave_get_pages`), set on each table it loads.
    ilv_get_pages: AtomicU8,

    /// Bytes of tables evicted while held, still charged until their last
    /// holder drops them (see [`TableCache::evict_shell`]).
    pending: AtomicU64,
    /// Bytes charged for shells and their dictionaries, less those pending
    /// ([`MetaCharge::count_as_shell`]).
    shell_bytes: AtomicU64,
    /// The counters and gauges of the two forms.
    forms: FormStats,
    /// Index and filter page reads and hits of every shell.
    meta_pages: Arc<MetaPageStats>,
    /// A promotion is in flight (at most one a store).
    promoting: AtomicBool,
    /// The most bytes [`TableCache::make_way`] may free: what its last walk
    /// found, or `u64::MAX` if tables were replaced since. 0 in a store where no
    /// iterator outlives a compaction. Changed under the lock.
    replaced_idle: AtomicU64,
    /// Handles made by [`TableCache::handle`] whose table has never loaded
    /// (`TableHandle::unloaded`).
    unloaded: AtomicU64,
    /// The tables that still have their `build-` names
    /// ([`TableCache::register_build`]). A leaf lock, taken only to open a
    /// file.
    building: Mutex<BTreeSet<u64>>,
    /// Table files pinned open (see "Pinned files" in the notes at the top);
    /// changed under the lock, or when a pinned file closes.
    pinned_files: AtomicU64,
    /// Openers waiting for a file to go idle (see [`TableCache::read_done`]).
    waiters: AtomicU64,
    /// Test hook, `Db::table_load_counts`: per table number, the loads of
    /// either form (`LoadedTable::load`) since the cache was made. Bumped once
    /// per successful load, off the hot path.
    loads: Mutex<std::collections::BTreeMap<u64, u64>>,
    /// For `Db::stats`: the store's read counters since the open, per reader
    /// thread; its tables' cold gets and scans count into them.
    read_stats: Arc<crate::table2::ReadCounters>,
    /// The readers' codec scratch not in use, each charged to the metadata
    /// share while the store keeps it. A packed read takes one and gives it
    /// back. In [`THREAD_SHARDS`] shards, one per reader thread (see
    /// [`TableCache::take_scratch`]), so readers never share a lock.
    scratch: Box<[ScratchShard]>,
    rings: Mutex<Rings>,
    /// Signalled when a file closes, a load or open ends, a handle drops,
    /// or a read ends while an opener waits.
    cv: Condvar,
}

impl fmt::Debug for TableCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableCache")
            .field("dir", &self.dir)
            .field("max_open", &self.max_open)
            .field("files", &self.files.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl TableCache {
    pub(crate) fn new(
        fs: Arc<dyn Fs>,
        dir: PathBuf,
        ledger: Arc<Ledger>,
        max_open: u64,
    ) -> Arc<TableCache> {
        Arc::new(TableCache {
            fs,
            dir,
            ledger,
            max_open,
            files: AtomicU64::new(0),
            opened: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
            pinned_files: AtomicU64::new(0),
            pending: AtomicU64::new(0),
            shell_bytes: AtomicU64::new(0),
            forms: FormStats::default(),
            meta_pages: Arc::new(MetaPageStats::default()),
            promoting: AtomicBool::new(false),
            replaced_idle: AtomicU64::new(0),
            unloaded: AtomicU64::new(0),
            pinned_tables: AtomicU64::new(0),
            pin_reserve: AtomicU64::new(u64::MAX),
            l0_reserve: AtomicU64::new(0),
            read_gap: Arc::new(AtomicU8::new(
                crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
            )),
            ilv_get_pages: AtomicU8::new(crate::table2::DEFAULT_ILV_GET_PAGES),
            waiters: AtomicU64::new(0),
            loads: Mutex::new(std::collections::BTreeMap::new()),
            read_stats: Arc::new(crate::table2::ReadCounters::default()),
            scratch: (0..THREAD_SHARDS)
                .map(|_| ScratchShard::default())
                .collect(),
            building: Mutex::default(),
            rings: Mutex::new(Rings::default()),
            cv: Condvar::new(),
        })
    }

    /// A reader's codec scratch, one the store keeps if one is free, else a
    /// new one (charged as it grows).
    ///
    /// From this thread's shard (its number mod [`THREAD_SHARDS`]) by one try
    /// of its lock, never a wait; with the shard empty, or another thread (one
    /// more than 16 apart in number) holding its lock now, a new one. A thread
    /// never touches another shard: taking another thread's free scratch would
    /// leave that thread to take a third's, and so on. So a shard keeps at
    /// most as many as packed reads ever ran at once on its threads: one while
    /// they read one at a time, so 16 (about 1 MiB, charged) for a store whose
    /// threads come and go, where one list kept as many as ran at once.
    fn take_scratch(&self) -> CodecScratch {
        count_scratch(|c| c.takes += 1);
        let free = match self.scratch[thread_shard()].try_pop() {
            Ok(sc) => sc,
            Err(()) => {
                count_scratch(|c| c.busy += 1);
                None
            }
        };
        // A plain charge to the metadata share: one that made room would
        // hold the cache (`MetaCharge::room`) from inside it, a cycle.
        free.unwrap_or_else(|| CodecScratch::new(Some(MetaCharge::new(&self.ledger, None))))
    }

    /// Lets go of the readers' codec scratch not in use (and its charge): with
    /// the tables, by `Db::empty_table_cache`. Every shard's, each lock waited
    /// for (off the read path).
    pub(crate) fn release_scratch(&self) {
        for sh in self.scratch.iter() {
            count_scratch(|c| c.waits += 1);
            let free = std::mem::take(&mut *sh.0.lock().unwrap_or_else(PoisonError::into_inner));
            drop(free);
        }
    }

    /// Gives a reader's codec scratch back (it stays charged while the store
    /// keeps it). To this thread's shard by one try of its lock; with another
    /// thread holding it now the scratch is dropped, with its charge (never
    /// given to another shard, which would gather what its threads never
    /// take).
    fn give_scratch(&self, sc: CodecScratch) {
        if let Err(sc) = self.scratch[thread_shard()].try_push(sc) {
            count_scratch(|c| c.busy += 1);
            drop(sc);
        }
    }

    /// Sets the file bytes whose metadata pins leave room for
    /// ([`pin_reserve`]).
    pub(crate) fn set_pin_reserve(&self, file_bytes: u64) {
        self.pin_reserve.store(file_bytes, Ordering::Relaxed);
    }

    /// Sets the file bytes of L0 at its compaction trigger, whose metadata a
    /// pin by the quarter rule leaves room for.
    pub(crate) fn set_l0_reserve(&self, file_bytes: u64) {
        self.l0_reserve.store(file_bytes, Ordering::Relaxed);
    }

    /// For `Db::stats`: the store's read counters.
    pub(crate) fn read_stats(&self) -> &Arc<crate::table2::ReadCounters> {
        &self.read_stats
    }

    /// Sets the reader gap of the point reads of tables loaded from now on:
    /// the store sets it once, before any table loads.
    pub(crate) fn set_read_gap(&self, gap: u8) {
        self.read_gap.store(gap, Ordering::Relaxed);
    }

    /// Sets `Options::interleave_get_pages` for the tables loaded from now on
    /// (the store sets it once, before any table loads).
    pub(crate) fn set_ilv_get_pages(&self, pages: u8) {
        self.ilv_get_pages.store(pages, Ordering::Relaxed);
    }

    /// The live gap's cell, shared with every table loaded.
    pub(crate) fn read_gap_cell(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.read_gap)
    }

    /// Whether `t` (`h`'s table, just loaded and charged) is pinned (see
    /// "Pinned tables" in the notes at the top).
    fn pins(&self, h: &TableHandle, t: &LoadedTable) -> bool {
        let own = h.own();
        // A replaced table is never pinned: the pin would last as long as the
        // old iterator.
        if own.paired || !own.current.load(Ordering::Relaxed) {
            return own.current.load(Ordering::Relaxed);
        }
        // F4: a pinned table is Full.
        if t.table.is_shell() {
            return false;
        }
        let limit = self.ledger.limits.metadata;
        let live = self.ledger.live().2;
        // The metadata of `bytes` file bytes, at `t`'s metadata per file byte.
        let meta = |bytes: &AtomicU64| {
            u128::from(bytes.load(Ordering::Relaxed)).saturating_mul(u128::from(t.metadata_bytes()))
                / u128::from(h.meta.size.max(1))
        };
        let leaves = |reserve: u128| {
            u128::from(live)
                .saturating_add(u128::from(limit / SHELL_PART))
                .saturating_add(reserve)
                <= u128::from(limit)
        };
        (live <= limit / PIN_FRACTION && leaves(meta(&self.l0_reserve)))
            || leaves(meta(&self.pin_reserve))
    }

    pub(crate) fn ledger(&self) -> &Arc<Ledger> {
        &self.ledger
    }

    pub(crate) fn stats(&self) -> TableCacheStats {
        TableCacheStats {
            max_open_files: self.max_open,
            open: self.files.load(Ordering::Acquire),
            opened: self.opened.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
            pinned: self.pinned_tables.load(Ordering::Relaxed),
            full: self.forms.full.load(Ordering::Relaxed),
            shells: self.forms.shells.load(Ordering::Relaxed),
            full_loads: self.forms.full_loads.load(Ordering::Relaxed),
            region_bytes: self.forms.region_bytes.load(Ordering::Relaxed),
            shell_loads: self.forms.shell_loads.load(Ordering::Relaxed),
            promotions: self.forms.promotions.load(Ordering::Relaxed),
            demotions: self.forms.demotions.load(Ordering::Relaxed),
            shell_evictions: self.forms.shell_evictions.load(Ordering::Relaxed),
            meta_page_reads: self.meta_pages.reads.load(Ordering::Relaxed),
            meta_page_hits: self.meta_pages.hits.load(Ordering::Relaxed),
            promote_failures: self.forms.promote_failures.load(Ordering::Relaxed),
        }
    }

    /// Counts `t` in its form's gauge: it entered a slot.
    fn count_in(&self, t: &LoadedTable) {
        self.forms.gauge(t).fetch_add(1, Ordering::Relaxed);
    }

    /// Takes `t` out of its form's gauge: it left a slot.
    fn count_out(&self, t: &LoadedTable) {
        let g = self.forms.gauge(t);
        // Never below 0 (a missed `count_in` would only skew the gauge).
        let mut n = g.load(Ordering::Relaxed);
        while n > 0 {
            // Release: see `has_demotable`.
            match g.compare_exchange_weak(n, n - 1, Ordering::Release, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => n = now,
            }
        }
    }

    fn id(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    fn lock(&self) -> Held<'_> {
        let rings = self.rings.lock().unwrap_or_else(PoisonError::into_inner);
        Held {
            rings,
            _mark: Mark::set(self.id()),
        }
    }

    fn wait<'a>(&'a self, h: Held<'a>) -> Held<'a> {
        let Held { rings, _mark } = h;
        let rings = self.cv.wait(rings).unwrap_or_else(PoisonError::into_inner);
        Held { rings, _mark }
    }

    /// Wakes every waiter. A waiter checks its condition under the lock,
    /// so the lock is taken first, unless this thread holds it (a drop
    /// under the lock): then no waiter can be between its check and its
    /// wait.
    fn wake(&self) {
        if HOLDING.with(Cell::get) != self.id() {
            drop(self.rings.lock().unwrap_or_else(PoisonError::into_inner));
        }
        self.cv.notify_all();
    }

    /// A handle for table `meta.number`, not loaded: for an L0 table its
    /// pinning one.
    pub(crate) fn handle(self: &Arc<Self>, meta: TableMeta, l0: bool) -> Arc<TableHandle> {
        self.unloaded.fetch_add(1, Ordering::Relaxed);
        let pinning = l0.then(|| meta.clone());
        let h = Arc::new(TableHandle {
            meta,
            pin: OnceLock::new(),
            slot: ArcSwapOption::empty(),
            home: Home::Own(Flags::new(true, l0), Some(Arc::clone(self))),
        });
        match pinning {
            None => h,
            Some(meta) => Arc::new(TableHandle {
                meta,
                pin: OnceLock::new(),
                slot: ArcSwapOption::empty(),
                home: Home::Pinning(h),
            }),
        }
    }

    /// The pinning handle of `h`'s table dropped: no version for new reads
    /// names the table any more. If an older reader still does, the table is
    /// evictable from now on.
    fn unpin(&self, h: &Arc<TableHandle>) {
        let own = h.own();
        let mut held = self.lock();
        own.current.store(false, Ordering::Relaxed);
        if own.kept.swap(false, Ordering::Relaxed) {
            self.pinned_tables.fetch_sub(1, Ordering::Relaxed);
            // The caller's reference is the last: the table goes with it.
            if Arc::strong_count(h) > 1 {
                held.push_meta(h);
                self.replaced_idle.store(u64::MAX, Ordering::Relaxed);
            }
        }
    }

    /// `h`'s table, one with a single handle, was replaced by a compaction, and
    /// an old reader still names it.
    fn replaced(&self, h: &TableHandle) {
        let _held = self.lock();
        h.own().current.store(false, Ordering::Relaxed);
        self.replaced_idle.store(u64::MAX, Ordering::Relaxed);
    }

    /// A handle for a table just written (a flush's in L0, a compaction's
    /// below), loaded: what `Table2::open` verifies (the footer, every
    /// filter and index page, and the whole-tree rules) is verified here
    /// whatever form F1 then holds it in (a shell keeps none of the bytes),
    /// and the table is in the cache for its first reads. A damaged page is
    /// `Corruption`, before the caller's manifest edit.
    pub(crate) fn register(
        self: &Arc<Self>,
        meta: TableMeta,
        l0: bool,
    ) -> Result<Arc<TableHandle>> {
        let h = self.handle(meta, l0);
        self.load_as(h.unpinned(), true)?;
        // Sets the pin of a pinning handle.
        h.table()?;
        Ok(h)
    }

    /// [`TableCache::register`] of an L0 table that still has its `build-`
    /// name (an open's replay renames its flushes together, after the last
    /// one). Its file opens under that name until [`TableCache::placed`].
    pub(crate) fn register_build(self: &Arc<Self>, meta: TableMeta) -> Result<Arc<TableHandle>> {
        self.building().insert(meta.number);
        self.register(meta, true)
    }

    /// Every table of [`TableCache::register_build`] has its final name.
    pub(crate) fn placed(&self) {
        self.building().clear();
    }

    fn building(&self) -> MutexGuard<'_, BTreeSet<u64>> {
        self.building.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Loads `h`'s table, or waits for the thread loading it. On success
    /// the table is in the handle's slot.
    fn load(self: &Arc<Self>, h: &Arc<TableHandle>) -> Result<Arc<LoadedTable>> {
        self.load_as(h, false)
    }

    /// [`TableCache::load`]; `whole`: the region is read and verified even
    /// if the table is then held as a shell ([`LoadedTable::load`]).
    fn load_as(self: &Arc<Self>, h: &Arc<TableHandle>, whole: bool) -> Result<Arc<LoadedTable>> {
        let own = h.own();
        let mut held = self.lock();
        loop {
            if let Some(t) = h.slot.load_full() {
                return Ok(t);
            }
            if !own.loading.load(Ordering::Relaxed) {
                own.loading.store(true, Ordering::Relaxed);
                break;
            }
            held = self.wait(held);
        }
        let l0 = own.paired && own.current.load(Ordering::Relaxed);
        drop(held);
        let r = LoadedTable::load(self, &h.meta, l0, whole);
        let mut held = self.lock();
        own.loading.store(false, Ordering::Relaxed);
        let r = r.map(|t| {
            let t = Arc::new(t);
            h.slot.store(Some(Arc::clone(&t)));
            self.count_in(&t);
            h.loaded_once(self);
            // A load of either form.
            self.opened.fetch_add(1, Ordering::Relaxed);
            *self
                .loads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(h.meta.number)
                .or_insert(0) += 1;
            // Pinned: L0's, and any that leaves the metadata share roomy
            // (see "Pinned tables" in the notes at the top). The charge for `t`
            // is already in `live`.
            if self.pins(h, &t) {
                // Once: a handle loads once while pinned.
                let first = if own.paired {
                    !own.kept.swap(true, Ordering::Relaxed)
                } else {
                    h.pin.set(Arc::clone(&t)).is_ok()
                };
                if first {
                    self.pinned_tables.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                held.push_meta(h);
                if !own.current.load(Ordering::Relaxed) && !t.table.is_shell() {
                    self.replaced_idle.store(u64::MAX, Ordering::Relaxed);
                }
            }
            t
        });
        // L0's estimate, charged first, may have passed the limit by itself and
        // so kept the shells. Its exact charge may not: then they make room now.
        if l0 && r.is_ok() {
            self.make_room(&mut held, 0);
        }
        drop(held);
        self.cv.notify_all();
        r
    }

    /// The open file of `slot`, opening it if it is closed: within
    /// `max_open_files`, closing an idle file first or waiting for one to
    /// be released if the bound is reached (see the notes at the top).
    pub(crate) fn open_file(self: &Arc<Self>, slot: &Arc<FileSlot>) -> Result<Arc<OpenFile>> {
        let mut held = self.lock();
        let token = loop {
            if let Some(f) = slot.file.load_full() {
                return Ok(f);
            }
            if slot.opening.load(Ordering::Relaxed) {
                held = self.wait(held);
                continue;
            }
            if self.files.load(Ordering::Acquire) < self.max_open {
                self.files.fetch_add(1, Ordering::AcqRel);
                slot.opening.store(true, Ordering::Relaxed);
                // From here the reservation is released by the token's
                // drop, on every path.
                break FileToken {
                    cache: Arc::clone(self),
                    pinned: false,
                };
            }
            if self.evict_file(&mut held) {
                continue;
            }
            // Every open file is in use. Announce the wait, then look once
            // more: a read that ended before the announcement is seen
            // here, one that ends after it wakes us (`read_done`).
            self.waiters.fetch_add(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            if !self.evict_file(&mut held) {
                held = self.wait(held);
            }
            self.waiters.fetch_sub(1, Ordering::SeqCst);
        };
        drop(held);
        let building = self.building().contains(&slot.number);
        let path = if building { build_path } else { table_path };
        let r = self.fs.open(&path(&self.dir, slot.number));
        let mut held = self.lock();
        slot.opening.store(false, Ordering::Relaxed);
        let mut token = token;
        let r = match r {
            Ok(file) => {
                // Pinned while fewer than half the places are (see
                // "Pinned files" in the notes at the top).
                let pin = 2 * self.pinned_files.load(Ordering::Relaxed) + 2 <= self.max_open;
                if pin {
                    self.pinned_files.fetch_add(1, Ordering::Relaxed);
                    token.pinned = true;
                }
                let f = Arc::new(OpenFile {
                    file,
                    used: AtomicBool::new(false),
                    _token: token,
                });
                slot.file.store(Some(Arc::clone(&f)));
                if pin {
                    // Set once: a pinned file is never closed while its
                    // slot lives, so the slot never opens again.
                    let _ = slot.pin.set(Arc::clone(&f));
                } else if !slot.in_ring.swap(true, Ordering::Relaxed) {
                    let Rings {
                        files, files_swept, ..
                    } = &mut *held.rings;
                    push_ring(files, files_swept, Arc::downgrade(slot));
                }
                Ok(f)
            }
            Err(e) => {
                // Releases the reservation (and wakes) under the lock.
                drop(token);
                Err(Error::from(e))
            }
        };
        drop(held);
        self.cv.notify_all();
        r
    }

    /// Called after a read through a table file ends (its guard or
    /// reference dropped): wakes openers waiting for an idle file. The
    /// fence pairs with the one in `open_file`: either the opener's second
    /// look sees this read's reference gone, or this sees the opener.
    pub(crate) fn read_done(&self) {
        fence(Ordering::SeqCst);
        if self.waiters.load(Ordering::Relaxed) > 0 {
            self.wake();
        }
    }

    /// Closes the least recently used idle table file, if there is one.
    /// Lock held. A file is idle if no read holds it: the slot's is its
    /// only reference. A read through a guard ([`FileSlot::read`]) does
    /// not show in the count; the swap that would close the file hands
    /// that read its own reference, so the file is put back instead.
    fn evict_file(&self, held: &mut Held<'_>) -> bool {
        let n = held.rings.files.len();
        for _ in 0..2 * n + 1 {
            let Some(w) = held.rings.files.pop_front() else {
                return false;
            };
            let Some(slot) = w.upgrade() else {
                continue;
            };
            let Some(f) = slot.file.load_full().filter(|_| slot.pin.get().is_none()) else {
                slot.in_ring.store(false, Ordering::Relaxed);
                continue;
            };
            // `f` and the slot: 2. A third is a read in progress.
            if f.used.swap(false, Ordering::Relaxed) || Arc::strong_count(&f) > 2 {
                held.rings.files.push_back(w);
                continue;
            }
            drop(f);
            match slot.file.swap(None) {
                Some(f) if Arc::strong_count(&f) == 1 => {
                    slot.in_ring.store(false, Ordering::Relaxed);
                    // Closes the file, then lowers `files`.
                    drop(f);
                    self.evicted.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                Some(f) => {
                    // A read took it meanwhile: put it back.
                    slot.file.store(Some(f));
                    held.rings.files.push_back(w);
                }
                None => slot.in_ring.store(false, Ordering::Relaxed),
            }
        }
        false
    }

    /// **F3, step 1:** demotes the least recently used unpinned Full
    /// table to a shell built from it with no I/O
    /// ([`TableCache::demote_locked`]), if there is one. Lock held. Shells
    /// in the ring are passed over with their reference bits kept. A Full
    /// table a read or compaction holds is demoted only if `allow_held`:
    /// the shell takes its slot, and its bytes stay live (pending) until
    /// the last holder drops it.
    fn demote_one(self: &Arc<Self>, held: &mut Held<'_>, allow_held: bool) -> bool {
        let n = held.rings.meta.len();
        for _ in 0..2 * n + 1 {
            let Some(w) = held.rings.meta.pop_front() else {
                return false;
            };
            let Some(h) = w.upgrade() else {
                continue;
            };
            let Some(t) = h.slot.load_full().filter(|_| !h.is_pinned()) else {
                h.own().in_ring.store(false, Ordering::Relaxed);
                continue;
            };
            if t.table.is_shell() {
                held.rings.meta.push_back(w);
                continue;
            }
            // `t` and the slot: 2. A third is a holder.
            let in_use = Arc::strong_count(&t) > 2;
            if t.take_used() || (in_use && !allow_held) {
                held.rings.meta.push_back(w);
                continue;
            }
            held.rings.meta.push_back(w);
            self.demote_locked(&h, t);
            return true;
        }
        false
    }

    /// Demotes `t`, `h`'s Full table, to a shell built from it with no I/O
    /// (F3): its root page copied and verified again, charged as it is (no
    /// room made: the caller is making room). If the shell cannot be built
    /// (the resident root fails its checks: a bug), the table is evicted
    /// instead. Lock held.
    ///
    /// The rule of `Charge::grow_locked`: the share is never over its limit,
    /// not even for a moment, while the Full table could still be released. So
    /// the Full table leaves the slot first, and its charge goes with it (or,
    /// if anyone still holds it, its bytes become pending and are freed when
    /// the last holder drops it); only then is the shell charged and put in
    /// the slot. Between the two the slot is empty, under the lock: a reader
    /// that finds it empty loads through [`TableCache::load`], which waits for
    /// the lock and then finds the shell.
    fn demote_locked(self: &Arc<Self>, h: &TableHandle, t: Arc<LoadedTable>) {
        let shell = t.table.demoted(Arc::clone(&self.meta_pages), t.charged());
        let gap = Arc::clone(&t.gap);
        drop(t);
        if let Some(old) = h.slot.swap(None) {
            self.count_out(&old);
            // The slot's reference and `old`: a third is a holder (an
            // `ArcSwap` guard's debt is paid by the swap).
            if Arc::strong_count(&old) > 1 {
                old.mark_pending();
            }
            // Dropped here if nothing else holds it: its charge is
            // released before the shell's is added.
            drop(old);
        }
        match shell {
            Ok(table) => {
                let s = Arc::new(LoadedTable::around(self, table, &gap));
                self.forms.demotions.fetch_add(1, Ordering::Relaxed);
                self.count_in(&s);
                h.slot.store(Some(s));
            }
            Err(_) => {
                h.own().in_ring.store(false, Ordering::Relaxed);
                self.evicted.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// **F3, step 2:** drops the least recently used unpinned shell from
    /// its slot (and so its file), if there is one. Lock held. Full tables
    /// in the ring are passed over (step 1 demotes them first). A shell a
    /// read holds is evicted only if `allow_held`: its slot empties, and its
    /// bytes, still live until the last holder drops it, are counted as
    /// pending so `make_room` does not evict more in their place.
    fn evict_shell(&self, held: &mut Held<'_>, allow_held: bool) -> bool {
        let n = held.rings.meta.len();
        for _ in 0..2 * n + 1 {
            let Some(w) = held.rings.meta.pop_front() else {
                return false;
            };
            let Some(h) = w.upgrade() else {
                continue;
            };
            // A pinned table (reloaded while the share was roomy) leaves
            // the ring: it is never evicted.
            let Some(t) = h.slot.load_full().filter(|_| !h.is_pinned()) else {
                h.own().in_ring.store(false, Ordering::Relaxed);
                continue;
            };
            if !t.table.is_shell() {
                held.rings.meta.push_back(w);
                continue;
            }
            // `t` and the slot: 2. A third is a holder.
            let in_use = Arc::strong_count(&t) > 2;
            if t.take_used() || (in_use && !allow_held) {
                held.rings.meta.push_back(w);
                continue;
            }
            if in_use {
                t.mark_pending();
            }
            drop(t);
            h.own().in_ring.store(false, Ordering::Relaxed);
            // Dropped here if nothing else holds it: its charge is
            // released, and its file closed. A get's guard shows as a holder
            // only now: the swap gave it a reference.
            if let Some(old) = h.slot.swap(None) {
                self.count_out(&old);
                if Arc::strong_count(&old) > 1 {
                    old.mark_pending();
                }
            }
            self.evicted.fetch_add(1, Ordering::Relaxed);
            self.forms.shell_evictions.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Whether a Full table that is not pinned is in a slot, from the gauges.
    /// Lock held: only a handle's drop changes them without it, and that
    /// lowers `pinned_tables` before `full`, which is read first here, so a
    /// demotable table is never missed.
    fn has_demotable(&self) -> bool {
        self.forms.full.load(Ordering::Acquire) > self.pinned_tables.load(Ordering::Relaxed)
    }

    /// Makes room until `extra` more metadata bytes fit the share, or
    /// nothing more can be done (F3). Lock held. In order: demote an idle
    /// Full table, then a held one; only when no Full table is left to
    /// demote, evict an idle shell, then a held one. A held table's bytes
    /// (pending) count as freed: they are, when its last holder drops it,
    /// with no further call here. Shells within their part (`SHELL_PART`)
    /// stay if the share would be over its limit without any of them. Returns
    /// whether `extra` fits; `false` means nothing more can be demoted or
    /// evicted to that end (`MetaCharge::set` charges regardless only then).
    fn make_room(self: &Arc<Self>, held: &mut Held<'_>, extra: u64) -> bool {
        while self.over_by(extra) {
            if self.has_demotable() && (self.demote_one(held, false) || self.demote_one(held, true))
            {
                continue;
            }
            // Read before the live bytes, which a shell's drop lowers first:
            // so what would remain is never taken as more than it is.
            let shells = self.shell_bytes.load(Ordering::Acquire);
            if shells <= self.ledger.limits.metadata / SHELL_PART
                && self.over_without(extra, shells)
            {
                return false;
            }
            if !self.evict_shell(held, false) && !self.evict_shell(held, true) {
                return false;
            }
        }
        true
    }

    /// Grows `charge`, a metadata [`Charge`] that holds `held` bytes (a
    /// compaction's range tombstone carry, its borrow), by up to `want` bytes
    /// within `limit` (the share's limit, less what the memtables borrowed
    /// from it). Room is made the way any metadata growth makes it
    /// ([`TableCache::make_room`]'s steps: demote the least recently used Full
    /// table to a shell, then evict a shell), with two differences: only
    /// tables nobody holds are touched (never a pinned table, never one a read
    /// or compaction holds), and no pending bytes count as freed, so the
    /// share's live bytes stay within `limit` at every moment, the evicted
    /// tables' bytes released before the borrow is charged. Returns the bytes
    /// added: `want` if they fit, or fit once room was made; else as many as
    /// fit once nothing idle is left to evict (0 included).
    ///
    /// Lock order: the cache lock alone, a leaf (see "Locks" in the notes
    /// at the top); under it only the ledger's atomic counters and the drops of
    /// evicted tables, which never take it again.
    pub(crate) fn borrow_evicting(
        self: &Arc<Self>,
        charge: &mut Charge,
        held: u64,
        want: u64,
        limit: u64,
    ) -> u64 {
        let none = AtomicU64::new(0);
        if want == 0 || charge.try_grow(held.saturating_add(want), limit, &none) {
            return want;
        }
        let mut guard = self.lock();
        // A lock-free growth elsewhere may take the room between the fit
        // and the charge: then room is made again, a bounded number of
        // times (each round evicts or finds nothing left to evict).
        for _ in 0..64 {
            while self.ledger.live().2.saturating_add(want) > limit {
                if self.has_demotable() && self.demote_one(&mut guard, false) {
                    continue;
                }
                // With every shell gone there would still be nothing to take.
                let shells = self.shell_bytes.load(Ordering::Acquire);
                if self.ledger.live().2.saturating_sub(shells) >= limit
                    || !self.evict_shell(&mut guard, false)
                {
                    break;
                }
            }
            budget::seam();
            let take = limit.saturating_sub(self.ledger.live().2).min(want);
            if take == 0 {
                return 0;
            }
            if charge.try_grow(held.saturating_add(take), limit, &none) {
                return take;
            }
        }
        0
    }

    /// The metadata bytes of the residents nobody holds, which the carry's
    /// borrow ([`TableCache::borrow_evicting`]) could free now: the charges of
    /// the unpinned tables in their slots that no read or compaction holds
    /// (demoted to a shell, then evicted, each releases its whole charge at
    /// once). Counted up to `enough`, then the walk stops.
    ///
    /// The ledger's counters cannot tell these from the residents readers
    /// hold (both are live bytes); this count can, from each table's
    /// holders (the `Arc`'s count, as [`TableCache::make_room`]'s steps
    /// read it): a resident counts once its last reader lets go, with no
    /// demotion or eviction needed first. The walk is over the metadata
    /// ring under the cache lock (a leaf); `Core::room_is_back` takes it
    /// only while a carry refusal is recorded and the counters alone show
    /// too little room.
    pub(crate) fn idle_bytes(&self, enough: u64) -> u64 {
        let held = self.lock();
        let mut idle = 0u64;
        for w in &held.rings.meta {
            if idle >= enough {
                break;
            }
            let Some(h) = w.upgrade() else {
                continue;
            };
            if h.is_pinned() {
                continue;
            }
            let Some(t) = h.slot.load_full() else {
                continue;
            };
            // `t` and the slot: 2. A third is a holder.
            if Arc::strong_count(&t) <= 2 {
                idle = idle.saturating_add(t.charged());
            }
        }
        idle
    }

    /// Whether `extra` more bytes would pass the share, pending bytes
    /// counted as freed.
    fn over_by(&self, extra: u64) -> bool {
        self.over_without(extra, 0)
    }

    /// [`TableCache::over_by`] with `less` of the live bytes gone.
    fn over_without(&self, extra: u64, less: u64) -> bool {
        self.ledger
            .live()
            .2
            .saturating_sub(self.pending.load(Ordering::SeqCst))
            .saturating_add(extra)
            .saturating_sub(less)
            > self.ledger.limits.metadata
    }

    /// **F1:** charges `bytes` to `charge` if they fit the share's free room
    /// now with no eviction and `reserve` bytes left over (pending bytes
    /// counted as freed, as [`TableCache::make_room`] counts them); returns
    /// whether they did. The decision and the charge are one
    /// compare-and-swap ([`MetaCharge::try_grow`]), so a lock-free growth
    /// elsewhere cannot take the room between them. A charge at or above
    /// `bytes` shrinks to it and fits.
    fn charge_if_fits(&self, charge: &mut MetaCharge, bytes: u64, reserve: u64) -> bool {
        match self.ledger.limits.metadata.checked_sub(reserve) {
            Some(limit) => charge.try_grow(bytes, limit),
            None => false,
        }
    }

    /// **F2:** whether a promotion of `t` (`h`'s shell) may start: none is in
    /// flight, its earlier one did not fail, and its Full charge fits the
    /// share's free room with `limit / 16` left over, or replaced tables may
    /// make way for it ([`TableCache::make_way`]). A relaxed pre-check
    /// for the get path; [`TableCache::promote`] decides again as it
    /// charges (one compare-and-swap).
    #[inline]
    fn may_promote(&self, h: &TableHandle, t: &LoadedTable) -> bool {
        if self.promoting.load(Ordering::Relaxed)
            || t.table.shell().is_none_or(|s| s.promote_failed())
        {
            return false;
        }
        let lacks = self.promotion_lacks(t);
        lacks == 0
            || planted(Canary::PromotionEvicts)
            || (lacks <= self.replaced_idle.load(Ordering::Relaxed)
                && h.own().current.load(Ordering::Relaxed))
    }

    /// Whether `shell`, `h`'s, fits Full, once replaced tables have made way for
    /// it if it does not and is in the current version: Full tables that are
    /// not current, not pinned and held by nobody are demoted, in ring order,
    /// until it fits, or none if all of them would not be enough. Their
    /// reference bits are not asked: a current table goes before any of them.
    /// See "Replaced tables" in the notes at the top.
    fn make_way(self: &Arc<Self>, h: &TableHandle, shell: &LoadedTable) -> bool {
        if self.promotion_fits(shell) || planted(Canary::PromotionEvicts) {
            return true;
        }
        if !h.own().current.load(Ordering::Relaxed) {
            return false;
        }
        let held = self.lock();
        let lacks = self.promotion_lacks(shell);
        let mut idle = 0u64;
        for w in &held.rings.meta {
            if idle >= lacks {
                break;
            }
            if let Some((_, t)) = replaced_idle(w) {
                let left = shell_charge(t.table.footer());
                idle = idle.saturating_add(t.charged().saturating_sub(left));
            }
        }
        if idle < lacks {
            self.replaced_idle.store(idle, Ordering::Relaxed);
            return false;
        }
        for w in &held.rings.meta {
            if self.promotion_fits(shell) {
                break;
            }
            if let Some((h, t)) = replaced_idle(w) {
                self.demote_locked(&h, t);
            }
        }
        self.promotion_fits(shell)
    }

    /// F2's room for `shell`: the share after the promotion, `live -
    /// shell's charge + wanted`, leaves at least `limit / 16` free. The
    /// free room counts the shell's own charge as free, as
    /// [`TableCache::charge_if_fits`] counts a charge's current bytes: the
    /// Full replaces it. While the region is read both are charged, so
    /// they must also fit the limit together, `live + wanted ≤ limit`
    /// (the rule of `Charge::grow_locked`: the share is never over its limit,
    /// not even for a moment, while something could be evicted). That second
    /// test binds only while the shell's charge is above `limit / 16`, a share
    /// below about 16 shells. Pending bytes count as live here.
    fn promotion_fits(&self, shell: &LoadedTable) -> bool {
        self.promotion_lacks(shell) == 0
    }

    /// The bytes that must go before `shell`'s promotion fits.
    fn promotion_lacks(&self, shell: &LoadedTable) -> u64 {
        let limit = self.ledger.limits.metadata;
        let live = self.ledger.live().2;
        live.saturating_add(shell.wanted())
            .saturating_sub(promotion_limit(limit, shell.charged()))
    }

    /// **F2: promotes `shell`, `h`'s shell, to Full** on this thread, if it
    /// may (the store-wide flag taken, the slot still holding `shell`, and
    /// F2's fit decided and charged in one compare-and-swap,
    /// [`MetaCharge::try_grow`]): charges its Full charge with no eviction,
    /// reads and verifies its region ([`Table2::promoted`]), charges the
    /// exact bytes (never evicting), and swaps the slot if it still holds
    /// `shell` and the exact charge fits with the margin (else the bytes are
    /// dropped and the shell's `wanted` becomes the exact charge). Readers
    /// holding the shell keep it until they drop it. A failed read or check
    /// leaves the shell (it reads paged), is counted in `promote_failures` and
    /// marks the shell so it is not tried again. Returns the Full table it
    /// installed.
    pub(crate) fn promote(
        self: &Arc<Self>,
        h: &TableHandle,
        shell: &Arc<LoadedTable>,
    ) -> Option<Arc<LoadedTable>> {
        if !shell.table.is_shell()
            || self
                .promoting
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return None;
        }
        let _flag = Promoting(&self.promoting);
        let evicts = planted(Canary::PromotionEvicts);
        let mut charge = MetaCharge::in_cache(self);
        {
            let _held = self.lock();
            let current = h.slot.load();
            if !current.as_ref().is_some_and(|c| Arc::ptr_eq(c, shell)) {
                return None;
            }
        }
        // F2's fit (`promotion_fits`), decided and charged in one
        // compare-and-swap: `live + wanted ≤ min(limit, limit − limit/16 + the
        // shell's charge)`, pending counted as freed.
        let within = promotion_limit(self.ledger.limits.metadata, shell.charged());
        if !evicts && !charge.try_grow(shell.wanted(), within) {
            return None;
        }
        if evicts {
            // The canary: room is made for the promotion.
            charge.set(shell.wanted());
        }
        let (table, bytes) = match shell.table.promoted() {
            Ok(r) => r,
            Err(_) => {
                // Counted, and not tried again.
                self.forms.promote_failures.fetch_add(1, Ordering::Relaxed);
                if let Some(s) = shell.table.shell() {
                    s.set_promote_failed();
                }
                return None;
            }
        };
        self.forms.full_loads.fetch_add(1, Ordering::Relaxed);
        self.forms.region_bytes.fetch_add(bytes, Ordering::Relaxed);
        let mut t = LoadedTable {
            table,
            used: AtomicBool::new(true),
            charge: None,
            gap: Arc::clone(&shell.gap),
            dicts: OnceLock::new(),
        };
        let exact = t.metadata_bytes();
        if evicts {
            charge.set(exact);
        } else if !charge.try_grow(exact, within) {
            // Installed only if the exact charge fits as the estimate had to,
            // in the same compare-and-swap (so a refused promotion never
            // charges past the limit, even for a moment). If not, the Full is
            // dropped and the shell stays, judged from now on by the exact
            // charge.
            if let Some(s) = shell.table.shell() {
                s.set_wanted(exact);
            }
            return None;
        }
        t.charge = Some(charge);
        let held = self.lock();
        let t = Arc::new(t);
        let current = h.slot.load_full();
        if !current.as_ref().is_some_and(|c| Arc::ptr_eq(c, shell)) {
            drop(current);
            drop(held);
            return None;
        }
        drop(current);
        let old = h.slot.swap(Some(Arc::clone(&t)));
        self.count_in(&t);
        self.forms.promotions.fetch_add(1, Ordering::Relaxed);
        if let Some(old) = old {
            self.count_out(&old);
            // The slot's reference, `shell` and `old`: a fourth is another
            // holder.
            if Arc::strong_count(&old) > 2 {
                old.mark_pending();
            }
        }
        drop(held);
        Some(t)
    }

    /// The demotion hook (F3): demotes `h`'s table if it is loaded Full and
    /// not pinned. Returns whether it did. No I/O.
    pub(crate) fn demote(self: &Arc<Self>, h: &TableHandle) -> bool {
        let _held = self.lock();
        if h.is_pinned() {
            return false;
        }
        match h.slot.load_full() {
            Some(t) if !t.table.is_shell() => {
                self.demote_locked(h, t);
                true
            }
            _ => false,
        }
    }

    /// Test hook, `Db::empty_table_cache`: unloads `h`'s table if it is
    /// loaded, not pinned and held by nothing but its slot, as eviction would
    /// (its charge released, its file closed), with no I/O. Returns whether it
    /// did.
    pub(crate) fn unload(self: &Arc<Self>, h: &TableHandle) -> bool {
        let h = h.home();
        let _held = self.lock();
        if h.is_pinned() {
            return false;
        }
        let Some(t) = h.slot.load_full() else {
            return false;
        };
        // `t` and the slot: 2. A third is a holder.
        if Arc::strong_count(&t) > 2 {
            return false;
        }
        drop(t);
        h.own().in_ring.store(false, Ordering::Relaxed);
        if let Some(old) = h.slot.swap(None) {
            self.count_out(&old);
        }
        self.evicted.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Test hook: the loads per table number ([`TableCache::loads`]).
    pub(crate) fn load_counts(&self) -> std::collections::BTreeMap<u64, u64> {
        self.loads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Waits until every handle of `handles` is gone: no version and no
    /// read holds the table any more (see "Deleting tables" in the notes
    /// at the top), or until `stop` holds (the store was poisoned or is
    /// shutting down). Returns whether every handle is gone. The caller holds
    /// none of them.
    ///
    /// `stop` is checked under the cache lock, so it must take no engine
    /// lock; whoever makes it true then calls [`TableCache::wake_waiters`],
    /// which takes the cache lock before it notifies, so no wakeup is lost.
    /// The store's `stop` also holds once a long-lived pin is live; a new pin
    /// wakes the waiters while a thread waits here (see "Deleting tables" in
    /// the notes at the top).
    pub(crate) fn wait_unreferenced(
        &self,
        handles: &[Weak<TableHandle>],
        stop: impl Fn() -> bool,
    ) -> bool {
        let mut held = self.lock();
        loop {
            if !handles.iter().any(|w| w.strong_count() > 0) {
                return true;
            }
            if stop() {
                return false;
            }
            held = self.wait(held);
        }
    }

    /// Wakes every thread waiting in the cache, so that a waiter whose
    /// `stop` condition just became true sees it.
    pub(crate) fn wake_waiters(&self) {
        self.wake();
    }
}

/// The table of `w`, an entry of the metadata ring, if it is Full, replaced, not
/// pinned and held by nobody. Lock held.
fn replaced_idle(w: &Weak<TableHandle>) -> Option<(Arc<TableHandle>, Arc<LoadedTable>)> {
    let h = w.upgrade()?;
    if h.own().current.load(Ordering::Relaxed) || h.is_pinned() {
        return None;
    }
    let t = h.slot.load_full()?;
    // `t` and the slot: 2. A third is a holder.
    (!t.table.is_shell() && Arc::strong_count(&t) <= 2).then_some((h, t))
}

// ---------------------------------------------------------------------------
// Deferred deletions

/// One compaction's inputs whose deletion a long-lived reader deferred.
#[derive(Debug)]
struct Deferred {
    /// In the groups they are deleted in.
    numbers: Vec<Vec<u64>>,
    /// The size of their files.
    bytes: u64,
    handles: Vec<Weak<TableHandle>>,
}

/// The store's deferred deletions (see "Deleting tables" in the module
/// docs): compactions' inputs, each compaction's as one entry, deleted
/// together once none of their handles is alive. The lock is a leaf: no
/// lock is taken under it, and no I/O runs under it.
#[derive(Debug, Default)]
pub(crate) struct DeferredTables {
    list: Mutex<Vec<Deferred>>,
    /// Entries in `list`, readable without the lock.
    len: AtomicU64,
}

impl DeferredTables {
    /// Defers one compaction's inputs: `numbers`, in the groups they are
    /// deleted in, the size of their files and their handles. No new version
    /// names them: from here on they are replaced tables to their cache (one with
    /// two handles is once its pinning handle drops).
    pub(crate) fn push(&self, numbers: Vec<Vec<u64>>, bytes: u64, handles: Vec<Weak<TableHandle>>) {
        // Before the list's lock, a leaf.
        for h in handles.iter().filter_map(Weak::upgrade) {
            if let Some(c) = h.cache().filter(|_| !h.own().paired) {
                c.replaced(&h);
            }
        }
        let mut l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        l.push(Deferred {
            numbers,
            bytes,
            handles,
        });
        // SeqCst, here and in `is_empty`: see `Core::request_purge`.
        self.len.store(l.len() as u64, Ordering::SeqCst);
    }

    /// Whether no deletion is deferred.
    pub(crate) fn is_empty(&self) -> bool {
        self.len.load(Ordering::SeqCst) == 0
    }

    /// The handles of every deferred table.
    pub(crate) fn handles(&self) -> Vec<Weak<TableHandle>> {
        let l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        l.iter().flat_map(|d| &d.handles).cloned().collect()
    }

    /// The size of the files whose deletion is deferred.
    pub(crate) fn bytes(&self) -> u64 {
        if self.is_empty() {
            return 0;
        }
        let l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        l.iter().fold(0, |a: u64, d| a.saturating_add(d.bytes))
    }

    /// Takes out every entry none of whose handles is alive and returns
    /// their groups of table numbers, in the order they were deferred. With
    /// `ignore_weak` (the `PurgeIgnoresWeak` canary) every entry.
    pub(crate) fn take_unreferenced(&self, ignore_weak: bool) -> Vec<Vec<u64>> {
        let mut l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = Vec::new();
        l.retain_mut(|d| {
            let gone = ignore_weak || d.handles.iter().all(|w| w.strong_count() == 0);
            if gone {
                out.append(&mut d.numbers);
            }
            !gone
        });
        self.len.store(l.len() as u64, Ordering::Release);
        out
    }
}

// ---------------------------------------------------------------------------
// Charges

/// A metadata charge whose growth goes through the cache (see the module
/// docs): before it grows, the cache evicts until the growth fits the
/// share. Without a cache it is a plain charge.
#[derive(Debug)]
pub(crate) struct MetaCharge {
    charge: Charge,
    bytes: u64,
    room: Option<Arc<TableCache>>,
    /// The bytes counted in `TableCache::pending` for this charge (see
    /// `TableCache::demote_locked`, `TableCache::evict_shell`); 0 if none.
    pending: AtomicU64,
    /// Counted in `TableCache::shell_bytes`, until pending.
    shell: bool,
}

impl Drop for MetaCharge {
    fn drop(&mut self) {
        // The pending count goes first, then the charge (with the field's
        // own drop): `make_room`, which reads `live` and then `pending`,
        // may see the bytes as still live but never as freed twice, so it
        // can evict too much for a moment. Only shells within their part it may
        // keep instead, until the next growth.
        let p = self.pending.load(Ordering::Relaxed);
        if p > 0
            && let Some(cache) = &self.room
        {
            cache.pending.fetch_sub(p, Ordering::SeqCst);
        } else if self.shell
            && let Some(cache) = &self.room
        {
            // The live bytes first: `make_room` reads them last.
            self.charge.set(0);
            cache.shell_bytes.fetch_sub(self.bytes, Ordering::Release);
        }
    }
}

impl MetaCharge {
    pub(crate) fn new(ledger: &Arc<Ledger>, room: Option<&Arc<TableCache>>) -> MetaCharge {
        MetaCharge {
            charge: Charge::new(ledger, budget::Kind::Metadata, 0),
            bytes: 0,
            room: room.cloned(),
            pending: AtomicU64::new(0),
            shell: false,
        }
    }

    /// Counts the charge, at its final size, as a shell's (the shell or one of
    /// its dictionaries) in `TableCache::shell_bytes`. Once.
    fn count_as_shell(&mut self) {
        debug_assert!(!self.shell);
        if let Some(cache) = &self.room {
            cache.shell_bytes.fetch_add(self.bytes, Ordering::AcqRel);
            self.shell = true;
        }
    }

    /// Counts the charge as pending: its table was evicted while held
    /// (see `TableCache::demote_locked`, `TableCache::evict_shell`). Once;
    /// lock held.
    pub(crate) fn mark_pending(&self) {
        if self.bytes > 0
            && let Some(cache) = &self.room
            && self
                .pending
                .compare_exchange(0, self.bytes, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            cache.pending.fetch_add(self.bytes, Ordering::SeqCst);
            if self.shell {
                cache.shell_bytes.fetch_sub(self.bytes, Ordering::Release);
            }
        }
    }

    /// A charge to `cache`'s ledger that makes room in it.
    pub(crate) fn in_cache(cache: &Arc<TableCache>) -> MetaCharge {
        MetaCharge::new(&cache.ledger, Some(cache))
    }

    /// Makes the charge `bytes` without making room or checking the share
    /// (a demotion's shell, under the lock, charged only after the larger Full
    /// charge it replaces was released or made pending,
    /// `TableCache::demote_locked`). A fit check charges through
    /// [`MetaCharge::try_grow`] instead.
    pub(crate) fn set_raw(&mut self, bytes: u64) {
        self.charge.set(bytes);
        self.bytes = bytes;
    }

    /// The bytes charged.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grows the charge to `bytes` only if the share's live bytes, less
    /// the bytes the cache counts as pending, stay within `limit` after it:
    /// the decision and the charge in one compare-and-swap
    /// ([`Charge::try_grow`]), never evicting. Returns whether it grew (a
    /// charge at or above `bytes` shrinks to it and returns true).
    pub(crate) fn try_grow(&mut self, bytes: u64, limit: u64) -> bool {
        let none = AtomicU64::new(0);
        let pending = self.room.as_ref().map_or(&none, |c| &c.pending);
        let grew = self.charge.try_grow(bytes, limit, pending);
        if grew {
            self.bytes = bytes;
        }
        grew
    }

    /// Makes the charge `bytes`. Growth that fits the share's free room
    /// (the test [`TableCache::make_room`] makes: live less pending, plus
    /// the growth, within the limit) is added with one compare-and-swap,
    /// without the cache lock; only growth that needs room made by
    /// eviction takes the lock (long-lived iterators on many threads grow
    /// their charges at every seek).
    pub(crate) fn set(&mut self, bytes: u64) {
        match &self.room {
            Some(cache) if bytes > self.bytes => {
                let limit = cache.ledger.limits.metadata;
                if !self.charge.try_grow(bytes, limit, &cache.pending) {
                    let mut held = cache.lock();
                    self.charge
                        .grow_locked(bytes, limit, &cache.pending, |extra| {
                            cache.make_room(&mut held, extra)
                        });
                }
            }
            _ => self.charge.set(bytes),
        }
        self.bytes = bytes;
    }
}

// ---------------------------------------------------------------------------
// Files

/// A table's file slot: the file while it is open. Owned by its table;
/// the cache's ring holds it weakly.
#[derive(Debug)]
pub(crate) struct FileSlot {
    number: u64,
    /// The file, pinned open: set once, closed only when the slot drops
    /// (its table was evicted or removed). Read with one load.
    pin: OnceLock<Arc<OpenFile>>,
    /// The file while it is open (a pinned one included).
    file: ArcSwapOption<OpenFile>,
    /// An open is in progress (cache lock).
    opening: AtomicBool,
    /// In the cache's file ring (cache lock).
    in_ring: AtomicBool,
}

impl FileSlot {
    pub(crate) fn new(number: u64) -> Arc<FileSlot> {
        Arc::new(FileSlot {
            number,
            pin: OnceLock::new(),
            file: ArcSwapOption::empty(),
            opening: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// Runs `read` on the open file, opening it through `cache` if it is
    /// closed. The hot path: the open file is pinned by an `ArcSwap` guard for
    /// the read, with no shared reference count; an eviction meanwhile cannot
    /// close it (see [`TableCache::evict_file`]). Waiting openers are woken
    /// after.
    #[inline]
    pub(crate) fn read<R>(
        self: &Arc<Self>,
        cache: &Arc<TableCache>,
        read: impl FnOnce(&dyn ReadableFile) -> io::Result<R>,
    ) -> Result<R> {
        // A pinned file is never evicted: no guard, and no opener can be
        // waiting for it to go idle.
        if let Some(f) = self.pin.get() {
            return read(f.file()).map_err(Error::from);
        }
        self.read_unpinned(cache, read)
    }

    /// [`FileSlot::read`] for a file that is not pinned.
    fn read_unpinned<R>(
        self: &Arc<Self>,
        cache: &Arc<TableCache>,
        read: impl FnOnce(&dyn ReadableFile) -> io::Result<R>,
    ) -> Result<R> {
        let g = self.file.load();
        let r = if let Some(f) = g.as_ref() {
            f.touch();
            let r = read(f.file());
            drop(g);
            r
        } else {
            drop(g);
            let f = cache.open_file(self)?;
            let r = read(f.file());
            drop(f);
            r
        };
        cache.read_done();
        r.map_err(Error::from)
    }
}

/// An open table file. The file is closed when the last reference drops,
/// and only then does its place in `max_open_files` free up.
#[derive(Debug)]
pub(crate) struct OpenFile {
    /// Declared first: dropped before the token.
    file: Arc<dyn ReadableFile>,
    used: AtomicBool,
    _token: FileToken,
}

impl OpenFile {
    pub(crate) fn file(&self) -> &(dyn ReadableFile + 'static) {
        &*self.file
    }

    fn touch(&self) {
        if !self.used.load(Ordering::Relaxed) {
            self.used.store(true, Ordering::Relaxed);
        }
    }
}

/// One place in `max_open_files`, released on drop.
#[derive(Debug)]
struct FileToken {
    cache: Arc<TableCache>,
    /// The file is pinned: counted in `TableCache::pinned_files`.
    pinned: bool,
}

impl Drop for FileToken {
    fn drop(&mut self) {
        if self.pinned {
            self.cache.pinned_files.fetch_sub(1, Ordering::Relaxed);
        }
        self.cache.files.fetch_sub(1, Ordering::AcqRel);
        self.cache.wake();
    }
}

// ---------------------------------------------------------------------------
// Loaded tables (table v2)

/// Bytes a loaded table holds besides [`Table2::resident_bytes`] and its
/// footer's two keys ([`LoadedTable::metadata_bytes`]): the table and its
/// engine wrapper, the engine's `TableHandle`, the file slot, the open
/// file and the slot reader with their `Arc` counts, and the file handle,
/// estimated at 64 bytes.
pub(crate) const TABLE_OVERHEAD: usize = size_of::<LoadedTable>()
    + size_of::<TableHandle>()
    + size_of::<FileSlot>()
    + size_of::<OpenFile>()
    + size_of::<SlotFile>()
    + 4 * 2 * size_of::<usize>()
    + 64;

/// The kind of entry a [`ValueKind`] is, as the engine's merge and drop
/// rules see it.
#[inline]
pub(crate) fn kind_of(k: ValueKind) -> Kind {
    match k {
        ValueKind::Tombstone => Kind::Tombstone,
        _ => Kind::Value,
    }
}

/// An open table v2 as the table cache holds it: the table, read through its
/// file slot (opened and closed by the cache within `max_open_files`), its
/// CLOCK reference bit and its metadata charge.
#[derive(Debug)]
pub(crate) struct LoadedTable {
    table: Table2,
    /// The table cache's reference bit: set on access, cleared by the CLOCK
    /// hand.
    used: AtomicBool,
    /// [`LoadedTable::metadata_bytes`], charged to the store's metadata
    /// share while the table lives, so a table a compaction removed counts
    /// until its last reader drops it.
    charge: Option<MetaCharge>,
    /// The reader gap `g` of its point reads, the table cache's when it
    /// loaded.
    gap: Arc<AtomicU8>,
    /// The table's dictionaries, made on its first packed read (each slot
    /// loaded, F14 checked, on its first packed read) and charged to the
    /// metadata share until the table drops (eviction, demotion, removal).
    /// A packed read takes no lock once they are made. The handle grows
    /// `TABLE_OVERHEAD` by `size_of::<OnceLock<Box<TableDicts>>>()` (16 B) on
    /// every table.
    dicts: OnceLock<Box<TableDicts>>,
}

/// Per slot: a loaded table's dictionaries, `slots[s - 1]` for directory slot
/// `s`, each loaded on the first packed read of its slot and kept, or its
/// failure kept (a negative result: the slot's packed reads are `Corruption`
/// without reading the region again while the table stays loaded); and the
/// charge of the entry itself.
#[derive(Debug)]
struct TableDicts {
    slots: Vec<OnceLock<SlotDict>>,
    charge: MetaCharge,
}

/// One directory slot's dictionary, charged to the metadata share while kept,
/// or why it failed F14.
#[derive(Debug)]
enum SlotDict {
    Loaded {
        dict: crate::compress::TableDict,
        charge: MetaCharge,
    },
    Bad(String),
}

impl TableDicts {
    /// The bytes charged for the entry and its loaded slots.
    fn charged(&self) -> u64 {
        self.slots
            .iter()
            .filter_map(OnceLock::get)
            .map(|s| match s {
                SlotDict::Loaded { charge, .. } => charge.bytes(),
                SlotDict::Bad(_) => 0,
            })
            .fold(self.charge.bytes(), u64::saturating_add)
    }

    /// Counts every charge as pending eviction.
    fn mark_pending(&self) {
        self.charge.mark_pending();
        for s in self.slots.iter().filter_map(OnceLock::get) {
            if let SlotDict::Loaded { charge, .. } = s {
                charge.mark_pending();
            }
        }
    }
}

/// The shards of a store's free codec scratch ([`TableCache::take_scratch`]);
/// 16, as `ReadCounters`' shards: up to 16 reader threads never share one.
pub(crate) const THREAD_SHARDS: usize = 16;

/// One shard of a store's free codec scratch, on cache lines of its own. Its
/// lock is only ever tried on the read path (held for one `pop` or `push`),
/// waited for only by `release_scratch`.
#[repr(align(128))]
#[derive(Debug, Default)]
struct ScratchShard(Mutex<Vec<CodecScratch>>);

impl ScratchShard {
    /// A free scratch, if any (`Ok(None)`: none here); `Err` when another
    /// thread holds the lock now.
    #[inline]
    fn try_pop(&self) -> std::result::Result<Option<CodecScratch>, ()> {
        match self.0.try_lock() {
            Ok(mut g) => Ok(g.pop()),
            Err(std::sync::TryLockError::Poisoned(p)) => Ok(p.into_inner().pop()),
            Err(std::sync::TryLockError::WouldBlock) => Err(()),
        }
    }

    /// Keeps `sc`; gives it back when another thread holds the lock now.
    #[inline]
    fn try_push(&self, sc: CodecScratch) -> std::result::Result<(), CodecScratch> {
        match self.0.try_lock() {
            Ok(mut g) => {
                g.push(sc);
                Ok(())
            }
            Err(std::sync::TryLockError::Poisoned(p)) => {
                p.into_inner().push(sc);
                Ok(())
            }
            Err(std::sync::TryLockError::WouldBlock) => Err(sc),
        }
    }
}

/// The next thread number [`scratch_shard`] hands out.
static SCRATCH_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// This thread's number, `usize::MAX` until it first asks for its shard.
    static SCRATCH_THREAD: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// This thread's shard of a store's free codec scratch, and of its iterators'
/// seqs: its number (handed out in the order threads first ask) mod [`THREAD_SHARDS`]; shard 0
/// once the thread's locals are gone.
#[inline]
pub(crate) fn thread_shard() -> usize {
    SCRATCH_THREAD
        .try_with(|t| {
            let n = t.get();
            if n != usize::MAX {
                return n;
            }
            let n = SCRATCH_THREADS.fetch_add(1, Ordering::Relaxed);
            t.set(n);
            n
        })
        .unwrap_or(0)
        % THREAD_SHARDS
}

/// Test hook: what this thread did with the readers' codec scratch of any
/// store since the thread started ([`scratch_locks`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScratchLocks {
    /// Codec scratch taken for a packed read.
    pub takes: u64,
    /// Blocking acquisitions of a lock on the readers' free scratch (a
    /// reader that may wait for another).
    pub waits: u64,
    /// Tries of the lock on this thread's own shard of the free scratch
    /// that found another thread holding it (and so went on without it).
    pub busy: u64,
}

thread_local! {
    /// [`scratch_locks`] of this thread.
    static SCRATCH_LOCKS: Cell<ScratchLocks> = const {
        Cell::new(ScratchLocks { takes: 0, waits: 0, busy: 0 })
    };
}

/// Test hook: [`ScratchLocks`] so far on this thread.
#[doc(hidden)]
pub fn scratch_locks() -> ScratchLocks {
    SCRATCH_LOCKS.with(Cell::get)
}

/// Counts on this thread's [`ScratchLocks`].
#[inline]
fn count_scratch(f: impl FnOnce(&mut ScratchLocks)) {
    let _ = SCRATCH_LOCKS.try_with(|c| {
        let mut k = c.get();
        f(&mut k);
        c.set(k);
    });
}

/// One reader's codec scratch: the buffer a stored value that crosses pages is
/// gathered into before its decode (65,536 B from its first use, so it never
/// grows), and the slot-0 decoder (made on its first use). Taken from the
/// store's list for one packed read and given back after; its bytes are
/// charged to the metadata share (reader-held) for as long as the store keeps
/// it. A table opened outside a store has no charge.
#[derive(Debug)]
pub(crate) struct CodecScratch {
    gather: Vec<u8>,
    zero: Option<crate::compress::ZeroDecoder>,
    charge: Option<MetaCharge>,
}

impl CodecScratch {
    fn new(charge: Option<MetaCharge>) -> CodecScratch {
        let mut sc = CodecScratch {
            gather: Vec::new(),
            zero: None,
            charge,
        };
        sc.recharge();
        sc
    }

    /// Charges what it holds now, if that changed.
    fn recharge(&mut self) {
        let bytes = (size_of::<CodecScratch>()
            + self.gather.capacity()
            + self.zero.as_ref().map_or(0, |z| z.memory_bytes())) as u64;
        if let Some(c) = self.charge.as_mut()
            && c.bytes() != bytes
        {
            c.set(bytes);
        }
    }

    /// The gather buffer, empty, at its full size.
    fn gather(&mut self) -> &mut Vec<u8> {
        self.gather.clear();
        if self.gather.capacity() < crate::compress::MAX_RAW_LEN {
            self.gather.reserve_exact(crate::compress::MAX_RAW_LEN);
            self.recharge();
        }
        &mut self.gather
    }

    /// The slot-0 decoder, made on the first use, and beside it the gathered
    /// bytes it may decode. Both stay in place: a buffer moved out here would
    /// be missing from the charge taken as the decoder is made.
    fn zero(&mut self) -> Result<(&mut crate::compress::ZeroDecoder, &[u8])> {
        if self.zero.is_none() {
            self.zero = Some(crate::compress::ZeroDecoder::new()?);
            self.recharge();
        }
        match self.zero.as_mut() {
            Some(z) => Ok((z, &self.gather)),
            None => Err(Error::corruption("a slot-0 decoder left unset")),
        }
    }
}

/// A point read's decode hook ([`crate::table2::Unpack`]): a packed value is
/// decoded straight from its frame or cached page into the result, with the
/// table's dictionary or by the reader's slot-0 decoder; a value
/// that crosses pages is gathered into the reader's scratch first. The scratch
/// is taken on first use and given back as the hook drops.
struct PointUnpack<'t> {
    table: &'t LoadedTable,
    scratch: Option<CodecScratch>,
    /// A packed value was decoded into the result.
    decoded: bool,
}

impl PointUnpack<'_> {
    /// The reader's codec scratch, taken on first use.
    fn scratch(&mut self) -> &mut CodecScratch {
        let table = self.table;
        self.scratch.get_or_insert_with(|| table.take_scratch())
    }
}

impl crate::table2::Unpack for PointUnpack<'_> {
    fn unpack(&mut self, slot: u16, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let table = self.table;
        let r = if slot == 0 {
            table.unpack_zero(Some(stored), out, self.scratch())
        } else {
            table.unpack(slot, stored, out)
        };
        self.decoded = r.is_ok();
        r
    }

    fn gather(&mut self) -> &mut Vec<u8> {
        self.scratch().gather()
    }

    fn read_stats(&self) -> Option<&crate::table2::ReadCounters> {
        self.table.read_stats().map(|s| &**s)
    }

    fn unpack_gathered(&mut self, slot: u16, out: &mut Vec<u8>) -> Result<()> {
        let table = self.table;
        let sc = self.scratch();
        let r = if slot == 0 {
            table.unpack_zero(None, out, sc)
        } else {
            table.unpack(slot, &sc.gather, out)
        };
        self.decoded = r.is_ok();
        r
    }
}

impl Drop for PointUnpack<'_> {
    fn drop(&mut self) {
        if let Some(sc) = self.scratch.take() {
            self.table.give_scratch(sc);
        }
    }
}

/// What one [`TableDicts`] entry holds beside the dictionaries' bytes (its
/// slots, at most 8, and some room), charged with the entry.
const DICT_ENTRY_BYTES: u64 = (size_of::<usize>()
    + size_of::<Arc<TableDicts>>()
    + size_of::<TableDicts>()
    + 2 * size_of::<usize>()
    + crate::page::MAX_DICTS * size_of::<OnceLock<SlotDict>>())
    as u64;

/// **F1's estimate of a table's Full charge**, from its footer: what its pages
/// `[filter_first, footer)` and index level 0's per-entry columns imply
/// ([`Table2::implied_bytes`]), its footer's two keys, [`TABLE_OVERHEAD`], and
/// the two parts only the index pages size: level 0's keys, taken as
/// `key_pages` keys of the table's mean key length (`raw_key_bytes / entries`)
/// in a buffer grown by doubling (the next power of two), and the fence, at 8
/// bytes a key page and 128 more. An estimate: a table whose separators are
/// longer than its mean key charges more once Full, and the growth makes room
/// as any charge does.
pub(crate) fn full_estimate(f: &crate::table2::Footer, pages: u32) -> u64 {
    let kp = u64::from(f.key_pages);
    let mean = f.raw_key_bytes.checked_div(f.entries).unwrap_or(0);
    let keys = kp
        .saturating_mul(mean)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX);
    Table2::implied_bytes(f, pages)
        .saturating_add((f.smallest.capacity() + f.largest.capacity()) as u64)
        .saturating_add(TABLE_OVERHEAD as u64)
        .saturating_add(keys)
        .saturating_add(kp.saturating_mul(8) + 128)
}

/// [`LoadedTable::metadata_bytes`] of `table`.
fn metadata_bytes_of(table: &Table2) -> u64 {
    let f = table.footer();
    table.resident_bytes()
        + (f.smallest.capacity() + f.largest.capacity()) as u64
        + TABLE_OVERHEAD as u64
}

/// What a shell of a table whose footer is `f` charges (A): its root frame,
/// its footer's two keys and `SHELL_OVERHEAD` ([`TABLE_OVERHEAD`] and the
/// shell's box). A flagged footer adds its range-tombstone list's columns
/// ([`FragList::column_bytes`] of its totals; the exact charge, once decoded,
/// is the list's `memory_bytes`).
pub(crate) fn shell_charge(f: &crate::table2::Footer) -> u64 {
    let rd = f.rd.as_ref().map_or(0, |rd| {
        FragList::column_bytes(u64::from(rd.fragments), u64::from(rd.seqs), rd.key_bytes)
    });
    crate::cache::PAGE_CHARGE
        + (f.smallest.capacity() + f.largest.capacity()) as u64
        + (TABLE_OVERHEAD + size_of::<crate::table2::Shell>()) as u64
        + rd
}

/// The manifest's record of table `meta` is its footer `f`: the entries, the
/// sequence numbers and, for a table without range tombstones, the bounds (one
/// with them: [`check_record_bounds`]). A record with narrower bounds would
/// make `get` miss a key `scan` returns.
fn check_record(meta: &TableMeta, f: &crate::table2::Footer) -> Result<()> {
    let n = meta.number;
    if (meta.entries, meta.min_seq, meta.max_seq) != (f.entries, f.min_seq, f.max_seq) {
        return Err(Error::corruption(format!(
            "table {n}: the manifest's entries, min_seq, max_seq ({}, {}, {}) are not the \
             table's ({}, {}, {})",
            meta.entries, meta.min_seq, meta.max_seq, f.entries, f.min_seq, f.max_seq
        )));
    }
    if meta.rd.is_none() && (&meta.smallest, &meta.largest) != (&f.smallest, &f.largest) {
        return Err(Error::corruption(format!(
            "table {n}: the manifest's smallest or largest key is not the table's"
        )));
    }
    Ok(())
}

/// Before anything is decoded: table `meta`'s record is tag 8 exactly when its
/// footer `f` is flagged, and tag 8's `rd_fragments`, `rd_min_seq` and
/// `rd_max_seq` are the footer's (which the section's decode checks against
/// the stream).
fn check_record_rd(meta: &TableMeta, f: &crate::table2::Footer) -> Result<()> {
    let n = meta.number;
    match (&meta.rd, &f.rd) {
        (None, None) => Ok(()),
        (Some(_), None) => Err(Error::corruption(format!(
            "table {n}: the manifest records it with range tombstones (tag 8), its footer has none"
        ))),
        (None, Some(_)) => Err(Error::corruption(format!(
            "table {n}: its footer has range tombstones, the manifest records it with tag 7"
        ))),
        (Some(_), Some(_)) if planted(Canary::RdSkipsManifestMatch) => Ok(()),
        (Some(m), Some(t)) => {
            if (m.fragments, m.min_seq, m.max_seq) != (t.fragments, t.min_seq, t.max_seq) {
                return Err(Error::corruption(format!(
                    "table {n}: the manifest's rd_fragments, rd_min_seq, rd_max_seq ({}, {}, {}) \
                     are not the table's ({}, {}, {})",
                    m.fragments, m.min_seq, m.max_seq, t.fragments, t.min_seq, t.max_seq
                )));
            }
            Ok(())
        }
    }
}

/// Once the list is decoded: a tag 8 record's `smallest`, `largest` and
/// `bound_flags` are the table's extended bounds
/// ([`crate::table2::extended_bounds`]).
fn check_record_bounds(meta: &TableMeta, table: &Table2) -> Result<()> {
    let Some(rd) = &meta.rd else {
        return Ok(());
    };
    if planted(Canary::RdSkipsManifestMatch) {
        return Ok(());
    }
    let (smallest, largest, flags) =
        crate::table2::extended_bounds(table.footer(), table.range_dels().map(|l| &**l));
    if (smallest.as_slice(), largest.as_slice(), flags)
        != (
            meta.smallest.as_slice(),
            meta.largest.as_slice(),
            rd.bound_flags,
        )
    {
        return Err(Error::corruption(format!(
            "table {}: the manifest's extended bounds or bound_flags are not the table's",
            meta.number
        )));
    }
    Ok(())
}

impl LoadedTable {
    /// Loads table `meta` through `cache`: its file within `max_open_files`
    /// (the slot opens it to learn its length), then its last two pages in one
    /// read ([`Table2::read_tail`]: the footer and the root index page,
    /// verified under the identity the manifest records, with the page count
    /// it records). Then:
    ///
    /// - **Full** if the table is in L0 (charged making room), or if
    ///   [`full_estimate`] fits the share's free room now with no eviction
    ///   (charged as it is), and then its exact charge does too: the region
    ///   `[filter_first, footer)` is read and verified ([`Table2::full_of`])
    ///   first;
    /// - **else a shell**: with no further read, charged making room (F3);
    ///   or, if the region was read (the estimate fit and the exact charge
    ///   did not, or `whole`), built from the Full form with no I/O and the
    ///   region's bytes dropped, its exact charge recorded as `wanted`.
    ///
    /// `whole` (a table just written, [`TableCache::register`]): the region is
    /// read and verified whatever the form. A failed load drops its charge.
    pub(crate) fn load(
        cache: &Arc<TableCache>,
        meta: &TableMeta,
        l0: bool,
        whole: bool,
    ) -> Result<LoadedTable> {
        let slot = FileSlot::new(meta.number);
        let len = slot.read(cache, |f| Ok(f.len()))?;
        let file: Arc<dyn ReadableFile> = Arc::new(SlotFile {
            slot,
            cache: Arc::clone(cache),
            len,
        });
        let pages = u32::try_from(meta.size.div_ceil(PAGE_SIZE as u64)).map_err(|_| {
            Error::corruption(format!(
                "table {}: {} bytes is more than 2^32 pages",
                meta.number, meta.size
            ))
        })?;
        if meta.size != u64::from(pages) * PAGE_SIZE as u64 {
            return Err(Error::corruption(format!(
                "table {}: {} bytes is not whole pages",
                meta.number, meta.size
            )));
        }
        let kernels = gluon_simd::kernels();
        let mut tail = Table2::read_tail(&*file, pages, &identity(meta), kernels)?;
        check_record_rd(meta, tail.footer())?;
        check_record(meta, tail.footer())?;
        let est = full_estimate(tail.footer(), pages);
        let mut charge = MetaCharge::in_cache(cache);
        // F1 keeps room for every other table not loaded yet to load as a
        // shell (this one's shell charge each), so that loading them never
        // demotes a table this load made Full.
        let others = cache.unloaded.load(Ordering::Relaxed).saturating_sub(1);
        let reserve = others.saturating_mul(shell_charge(tail.footer()));
        let fits = if l0 {
            charge.set(est);
            true
        } else {
            cache.charge_if_fits(&mut charge, est, reserve)
        };
        // A load that reads the region although its estimate did not fit
        // (`whole`) charges the section's columns first, as a shell does: the
        // list is never decoded uncharged.
        if !fits && whole && tail.footer().rd.is_some() {
            charge.set(shell_charge(tail.footer()));
        }
        // The `RdEngineChargeAfterDecode` canary: the charge is dropped
        // before the decode, on every path, and taken again after it.
        let planted_after = planted(Canary::RdEngineChargeAfterDecode);
        let held_before = charge.bytes();
        if planted_after {
            charge.set_raw(0);
        }
        let table = if fits || whole {
            let (table, bytes) = Table2::full_of(tail, file, kernels)?;
            if planted_after {
                charge.set_raw(held_before);
            }
            cache.forms.full_loads.fetch_add(1, Ordering::Relaxed);
            cache.forms.region_bytes.fetch_add(bytes, Ordering::Relaxed);
            let exact = metadata_bytes_of(&table);
            // Full only if the exact charge fits as the estimate had to (L0:
            // always, making room).
            if l0 || (fits && cache.charge_if_fits(&mut charge, exact, reserve)) {
                table
            } else {
                let shell = table.demoted(Arc::clone(&cache.meta_pages), exact)?;
                cache.forms.shell_loads.fetch_add(1, Ordering::Relaxed);
                shell
            }
        } else {
            // A flagged shell reads its section, `[rd_first, index_first)`, in
            // one more read, charged first (the shell's charge holds the
            // list's columns).
            if tail.footer().rd.is_some() && !planted_after {
                charge.set(shell_charge(tail.footer()));
            }
            Table2::read_section(&*file, &mut tail, kernels)?;
            let table = Table2::shell_of(tail, file, kernels, Arc::clone(&cache.meta_pages), est)?;
            cache.forms.shell_loads.fetch_add(1, Ordering::Relaxed);
            table
        };
        check_record_bounds(meta, &table)?;
        let mut table = table;
        table.set_ilv_get_pages(cache.ilv_get_pages.load(Ordering::Relaxed));
        let mut t = LoadedTable {
            table,
            used: AtomicBool::new(false),
            charge: None,
            gap: cache.read_gap_cell(),
            dicts: OnceLock::new(),
        };
        charge.set(t.metadata_bytes());
        if t.table.is_shell() {
            charge.count_as_shell();
        }
        t.charge = Some(charge);
        Ok(t)
    }

    /// `table` (a demotion's shell, F3) charged to `cache` as it is, with
    /// no room made (the caller holds the lock, is making room, and has
    /// already released the Full table's charge or made it pending).
    /// `gap` is its reader gap.
    fn around(cache: &Arc<TableCache>, table: Table2, gap: &Arc<AtomicU8>) -> LoadedTable {
        let mut t = LoadedTable {
            table,
            used: AtomicBool::new(false),
            charge: None,
            gap: Arc::clone(gap),
            dicts: OnceLock::new(),
        };
        let mut charge = MetaCharge::in_cache(cache);
        charge.set_raw(t.metadata_bytes());
        charge.count_as_shell();
        t.charge = Some(charge);
        t
    }

    /// The bytes charged for the table now (its exact metadata bytes once
    /// loaded); for a table opened outside a store, its metadata bytes.
    pub(crate) fn charged(&self) -> u64 {
        self.charge
            .as_ref()
            .map_or_else(|| self.metadata_bytes(), MetaCharge::bytes)
    }

    /// The charge the table takes Full: its charge when Full.
    pub(crate) fn wanted(&self) -> u64 {
        match self.table.shell() {
            Some(s) => s.wanted(),
            None => self.charged(),
        }
    }

    /// `table` around a table opened outside a store (tests): not charged.
    #[cfg(test)]
    pub(crate) fn fixed(table: Table2) -> LoadedTable {
        LoadedTable {
            table,
            used: AtomicBool::new(false),
            charge: None,
            gap: Arc::new(AtomicU8::new(
                crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
            )),
            dicts: OnceLock::new(),
        }
    }

    /// The cache this table is charged to (none for a table opened outside a
    /// store).
    fn cache(&self) -> Option<&Arc<TableCache>> {
        self.charge.as_ref().and_then(|c| c.room.as_ref())
    }

    /// For `Db::stats`: the read counters of the store the table is charged to
    /// (none for a table opened outside a store).
    #[inline]
    pub(crate) fn read_stats(&self) -> Option<&Arc<crate::table2::ReadCounters>> {
        self.cache().map(|c| &c.read_stats)
    }

    /// The bytes charged for the table's dictionaries (0 until a packed read
    /// loaded them).
    pub(crate) fn dict_charged(&self) -> u64 {
        self.dicts.get().map_or(0, |d| d.charged())
    }

    /// This table's dictionary entry, made (and its own bytes charged, with
    /// room made) on the table's first packed read; kept in the table, so a
    /// packed read once it is made takes no lock and no map lookup. `None` for
    /// a table opened outside a store.
    #[inline]
    fn dict_entry(&self) -> Option<&TableDicts> {
        if let Some(d) = self.dicts.get() {
            return Some(d);
        }
        self.make_dict_entry()
    }

    /// [`LoadedTable::dict_entry`]'s first call: the entry made and charged.
    /// Another reader may win the race: its entry (and charge) stands, and
    /// this one is dropped.
    #[cold]
    #[inline(never)]
    fn make_dict_entry(&self) -> Option<&TableDicts> {
        let cache = self.cache()?;
        DICT_MAP_LOOKUPS.with(|c| c.set(c.get() + 1));
        let n = self.table.footer().codec.dicts.len();
        let mut charge = MetaCharge::in_cache(cache);
        charge.set(DICT_ENTRY_BYTES);
        if self.table.is_shell() {
            charge.count_as_shell();
        }
        let made = Box::new(TableDicts {
            slots: (0..n).map(|_| OnceLock::new()).collect(),
            charge,
        });
        Some(self.dicts.get_or_init(|| made))
    }

    /// Slot `slot`'s dictionary in `entry`, loaded on the slot's first packed
    /// read: read and checked (F14) outside any lock, charged with room made,
    /// then kept unless another reader won the race. A slot that fails F14
    /// keeps its failure: later reads are `Corruption` with no read. An I/O
    /// error keeps nothing (the next read tries again).
    fn slot_dict<'e>(
        &self,
        entry: &'e TableDicts,
        slot: u16,
    ) -> Result<&'e crate::compress::TableDict> {
        let id = self.table.footer().object_id;
        let Some(cell) = usize::from(slot)
            .checked_sub(1)
            .and_then(|i| entry.slots.get(i))
        else {
            return Err(Error::corruption(format!(
                "table {id}: a packed value of dictionary slot {slot}, past the directory's {}",
                entry.slots.len()
            )));
        };
        if cell.get().is_none()
            && let Some(cache) = self.cache()
        {
            let got = match self.table.load_dict(slot) {
                Ok(dict) => {
                    let mut charge = MetaCharge::in_cache(cache);
                    charge.set(dict.as_bytes().len() as u64);
                    if self.table.is_shell() {
                        charge.count_as_shell();
                    }
                    SlotDict::Loaded { dict, charge }
                }
                Err(Error::Corruption(m)) => SlotDict::Bad(m),
                Err(e) => return Err(e),
            };
            // A lost race drops this one (and its charge).
            let _ = cell.set(got);
        }
        match cell.get() {
            Some(SlotDict::Loaded { dict, .. }) => Ok(dict),
            Some(SlotDict::Bad(m)) => Err(Error::Corruption(m.clone())),
            None => Err(Error::corruption("a dictionary slot left unset")),
        }
    }

    /// Decodes `stored`, a packed value of dictionary slot `slot` read from
    /// this table's pages, into `out` (replaced: exactly the value on success,
    /// empty on an error). The slot's dictionary, loaded on its first packed
    /// read, is read where this table keeps it: `self` is borrowed for the
    /// decode, and a table lets go of its dictionaries only as it drops.
    /// `Corruption` when the value fails F6, F7 or F9 or its slot's dictionary
    /// failed F14.
    #[cold]
    #[inline(never)]
    pub(crate) fn unpack(&self, slot: u16, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        if slot == 0 {
            // No dictionary: the reader's slot-0 decoder, borrowed for this
            // decode.
            let mut sc = self.take_scratch();
            let r = self.unpack_zero(Some(stored), out, &mut sc);
            self.give_scratch(sc);
            return r;
        }
        self.count_decode();
        let id = self.table.footer().object_id;
        let r = match self.dict_entry() {
            Some(entry) => {
                crate::compress::unpack_append(stored, self.slot_dict(entry, slot)?, out)
            }
            // A table opened outside a store: its dictionary read per value.
            None => crate::compress::unpack_append(stored, &self.table.load_dict(slot)?, out),
        };
        r.map_err(|e| match e {
            Error::Corruption(m) => Error::Corruption(format!(
                "table {id}: a packed value of dictionary slot {slot}: {m}"
            )),
            e => e,
        })
    }

    /// Counts one decode of a packed value ([`crate::Db::value_decodes`]).
    #[inline]
    fn count_decode(&self) {
        if let Some(s) = self.read_stats() {
            s.add(crate::table2::ReadCounter::Decodes, 1);
        }
    }

    /// A slot-0 packed value `stored` (`None`: the bytes gathered in `sc`)
    /// appended to `out` (empty) by the reader's slot-0 decoder in `sc`
    /// (`decompress_block_append`: no zero-fill, no copy). `Corruption` when it
    /// fails F6, F7 or F9.
    #[cold]
    #[inline(never)]
    fn unpack_zero(
        &self,
        stored: Option<&[u8]>,
        out: &mut Vec<u8>,
        sc: &mut CodecScratch,
    ) -> Result<()> {
        out.clear();
        self.count_decode();
        let r = sc
            .zero()
            .and_then(|(z, gathered)| z.unpack_append(stored.unwrap_or(gathered), out));
        r.map_err(|e| match e {
            Error::Corruption(m) => Error::Corruption(format!(
                "table {}: a packed value of dictionary slot 0: {m}",
                self.table.footer().object_id
            )),
            e => e,
        })
    }

    /// A reader's codec scratch: the store's (charged), or for a table opened
    /// outside a store one of its own.
    fn take_scratch(&self) -> CodecScratch {
        match self.cache() {
            Some(c) => c.take_scratch(),
            None => CodecScratch::new(None),
        }
    }

    /// Gives `sc` back to the store (dropped outside one).
    fn give_scratch(&self, sc: CodecScratch) {
        if let Some(c) = self.cache() {
            c.give_scratch(sc);
        }
    }

    /// The open table v2.
    #[inline]
    pub(crate) fn table(&self) -> &Table2 {
        &self.table
    }

    /// The bytes the table holds in memory, charged to the metadata share:
    /// [`Table2::resident_bytes`] (Full: filter and index pages, index
    /// level 0, the fence; a shell: its root page's frame), the footer's two
    /// keys and [`TABLE_OVERHEAD`]. A shell's charge is `PAGE_CHARGE`, its
    /// keys and `SHELL_OVERHEAD`, a constant ([`Table2::resident_bytes`] plus
    /// `TABLE_OVERHEAD`).
    pub(crate) fn metadata_bytes(&self) -> u64 {
        metadata_bytes_of(&self.table)
    }

    /// Sets the table cache's reference bit, if clear.
    #[inline]
    pub(crate) fn touch(&self) {
        if !self.used.load(Ordering::Relaxed) {
            self.used.store(true, Ordering::Relaxed);
        }
    }

    /// Counts the table's metadata charge as pending eviction: it was evicted
    /// from its slot while held.
    pub(crate) fn mark_pending(&self) {
        if let Some(c) = &self.charge {
            c.mark_pending();
        }
        // The dictionaries go with the table.
        if let Some(d) = self.dicts.get() {
            d.mark_pending();
        }
    }

    /// Clears the reference bit; returns whether it was set.
    pub(crate) fn take_used(&self) -> bool {
        self.used.swap(false, Ordering::Relaxed)
    }

    /// The newest version of `key` at `snapshot` in this table: the filter
    /// (`hash` is `key_hash(key)`; a shell's filter page is probed through the
    /// cache inside the walk), the fence (a shell's descent), then
    /// `Table2::get_value_gap` at the store's reader gap through the block
    /// cache view `cache` (a miss reads and verifies what the read needs and
    /// caches it; a hit verifies nothing; a large value is read from the file,
    /// bypassing the cache). The value goes to `out` (cleared first, then
    /// reserved to the value's length); its kind and seq (an entry cache fill
    /// records it) are returned, `None` if the table holds no version of `key`
    /// visible at `snapshot`.
    #[inline]
    pub(crate) fn get<C: Table2Cache>(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
    ) -> Result<Option<(ValueKind, Seq)>> {
        if !self.table.may_contain(hash) {
            return Ok(None);
        }
        // The filter's hash is reused by the page search. A packed value is
        // decoded by the hook straight into `out`, from its frame or cached
        // page.
        let mut up = PointUnpack {
            table: self,
            scratch: None,
            decoded: false,
        };
        let Some(f) = self.table.get_value_unpacked(
            key,
            hash,
            snapshot,
            cache,
            out,
            self.gap.load(Ordering::Relaxed),
            &mut up,
        )?
        else {
            return Ok(None);
        };
        if crate::table2::is_packed(f.kind) && !up.decoded {
            return Err(self.packed_unread(out));
        }
        Ok(Some((f.kind, f.seq)))
    }

    /// A get found a packed value that no read path decoded (none does so):
    /// `out` is cleared, never lent as the value.
    #[cold]
    #[inline(never)]
    fn packed_unread(&self, out: &mut Vec<u8>) -> Error {
        out.clear();
        Error::corruption(format!(
            "table {}: a packed value the read did not decode",
            self.table.footer().object_id
        ))
    }

    /// prefetches the filter block `hash` probes.
    #[inline]
    pub(crate) fn prefetch_filter(&self, hash: u64) {
        self.table.prefetch_filter(hash);
    }
}

/// The identity table `meta` is bound to: the file number, the origin store
/// and shard, and the table's nonce.
pub(crate) fn identity(meta: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: meta.store_uuid,
        origin_shard: meta.origin_shard,
        object_id: meta.number,
        nonce: meta.nonce,
    }
}

/// A table file as `Table2` reads it: every read goes through the table's
/// [`FileSlot`], so the file is open only within `max_open_files`.
#[derive(Debug)]
struct SlotFile {
    slot: Arc<FileSlot>,
    cache: Arc<TableCache>,
    /// The file's length, read when the table was loaded.
    len: u64,
}

/// An engine error as the `io::Error` a `ReadableFile` returns; `Table2`
/// turns it back with `Error::from`, so an I/O error keeps its kind.
fn to_io(e: Error) -> io::Error {
    match e {
        Error::Io(e) | Error::NoSpace(e) => e,
        other => io::Error::other(other),
    }
}

impl ReadableFile for SlotFile {
    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.slot
            .read(&self.cache, |f| f.read_exact_at(offset, buf))
            .map_err(to_io)
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        // The only caller that passes a spare is a table iterator's
        // read-ahead, whose buffer is never cached: it is reused whenever
        // it is large enough (the file decides), so a scan allocates its
        // buffer only while its read size grows, and not again for a
        // shorter read at a table's end or in the next table of a level. The
        // buffer is at most `READAHEAD_PAGES` pages, or one longer group.
        self.slot
            .read(&self.cache, |f| f.read_block(offset, len, spare))
            .map_err(to_io)
    }

    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        self.slot
            .read(&self.cache, |f| f.read_split(offset, head, out, len))
            .map_err(to_io)
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn path(&self) -> Option<PathBuf> {
        Some(table_path(&self.cache.dir, self.slot.number))
    }
}

// ---------------------------------------------------------------------------
// Handles

/// A table of a version: what the manifest records, and the slot its
/// contents load into (see the notes at the top).
pub(crate) struct TableHandle {
    pub meta: TableMeta,
    /// The table, pinned: set once, never evicted while the handle lives
    /// (L0's, and tables loaded while the metadata share was roomy). The
    /// hot path reads it with one load.
    pin: OnceLock<Arc<LoadedTable>>,
    /// The table while it is loaded (pinned ones included). Empty in a pinning
    /// handle.
    slot: ArcSwapOption<LoadedTable>,
    home: Home,
}

/// Where a handle's table is loaded (see "Two handles for an L0 table" in the
/// notes at the top).
///
/// The flags fill the bytes beside the tag: every handle's size is part of
/// [`TABLE_OVERHEAD`].
enum Home {
    /// In the handle's own slot. No cache: a handle made around a table opened
    /// outside a store (tests), which stays loaded.
    Own(Flags, Option<Arc<TableCache>>),
    /// In the slot of the table's other handle: this one pins it.
    Pinning(Arc<TableHandle>),
}

/// What the cache keeps for a handle with a slot of its own.
struct Flags {
    /// A load is in progress (cache lock).
    loading: AtomicBool,
    /// In the cache's metadata ring (cache lock).
    in_ring: AtomicBool,
    /// Counted in `TableCache::unloaded`: the table has never loaded.
    unloaded: AtomicBool,
    /// Has, or had, a pinning handle: only that one pins the table.
    paired: bool,
    /// Not known to be replaced (see "Replaced tables" in the notes at the
    /// top); if `paired`, its pinning handle lives. Changed under the cache lock.
    current: AtomicBool,
    /// Loaded while `current`: not evicted until the pinning handle drops
    /// (cache lock).
    kept: AtomicBool,
}

impl Flags {
    fn new(unloaded: bool, paired: bool) -> Flags {
        Flags {
            loading: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
            unloaded: AtomicBool::new(unloaded),
            paired,
            current: AtomicBool::new(true),
            kept: AtomicBool::new(false),
        }
    }
}

impl fmt::Debug for TableHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableHandle")
            .field("meta", &self.meta)
            .field("pinned", &self.is_pinned())
            .field("loaded", &self.home().slot.load().is_some())
            .finish()
    }
}

impl Drop for TableHandle {
    fn drop(&mut self) {
        if let Home::Pinning(h) = &self.home {
            // Before the table may be evicted: the pin counts as a holder.
            drop(self.pin.take());
            if let Some(c) = h.cache() {
                c.unpin(h);
            }
            return;
        }
        // `TableCache::wait_unreferenced` waits for this.
        if let Some(c) = self.cache() {
            if self.pin.get().is_some() {
                c.pinned_tables.fetch_sub(1, Ordering::Relaxed);
            }
            if let Some(t) = self.slot.load().as_ref() {
                c.count_out(t);
            }
            self.loaded_once(c);
            c.wake();
        }
    }
}

impl TableHandle {
    /// A handle around `table`, opened outside any table cache; it is
    /// never evicted. For tests and test hooks.
    #[cfg(test)]
    pub(crate) fn fixed(meta: TableMeta, table: Arc<LoadedTable>) -> Arc<TableHandle> {
        Arc::new(TableHandle {
            meta,
            pin: OnceLock::from(Arc::clone(&table)),
            slot: ArcSwapOption::new(Some(table)),
            home: Home::Own(Flags::new(false, false), None),
        })
    }

    /// The handle whose slot the table loads into.
    fn home(&self) -> &TableHandle {
        match &self.home {
            Home::Own(..) => self,
            Home::Pinning(h) => h,
        }
    }

    fn own(&self) -> &Flags {
        match &self.home {
            Home::Own(flags, _) => flags,
            Home::Pinning(h) => h.own(),
        }
    }

    fn cache(&self) -> Option<&Arc<TableCache>> {
        match &self.home {
            Home::Own(_, cache) => cache.as_ref(),
            Home::Pinning(h) => h.cache(),
        }
    }

    /// Whether this handle pins its table for as long as it lives, and
    /// [`TableHandle::unpinned`] is another.
    pub(crate) fn is_pinning(&self) -> bool {
        matches!(self.home, Home::Pinning(_))
    }

    /// The table's handle for a reader that lives across calls: it keeps the
    /// file, but the metadata only while the table is in the current version.
    /// It outlives the pinning handle, so it is also what a deletion waits for.
    pub(crate) fn unpinned(self: &Arc<Self>) -> &Arc<TableHandle> {
        match &self.home {
            Home::Own(..) => self,
            Home::Pinning(h) => h,
        }
    }

    /// Whether the table may not be evicted now.
    fn is_pinned(&self) -> bool {
        self.pin.get().is_some() || self.own().kept.load(Ordering::Relaxed)
    }

    /// Takes the handle out of `cache`'s count of tables never loaded, once.
    fn loaded_once(&self, cache: &TableCache) {
        if self.own().unloaded.swap(false, Ordering::Relaxed) {
            cache.unloaded.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// The table, loaded if it is not: for a read that holds it for a
    /// while (an iterator), or a check.
    pub(crate) fn table(self: &Arc<Self>) -> Result<Arc<LoadedTable>> {
        if let Some(t) = self.pin.get() {
            return Ok(Arc::clone(t));
        }
        if let Home::Pinning(h) = &self.home {
            let t = h.table()?;
            return Ok(Arc::clone(self.pin.get_or_init(|| t)));
        }
        if let Some(t) = self.slot.load_full() {
            t.touch();
            return Ok(t);
        }
        match self.cache() {
            Some(c) => c.load(self),
            None => Err(Error::corruption(format!(
                "table {} has no contents and no cache",
                self.meta.number
            ))),
        }
    }

    /// Runs `f` on the table, loaded if it is not. The hot path: a pinned
    /// table is one load of the pin (no reference count, no reference
    /// bit); an unpinned loaded table is held by an `ArcSwap` guard, with
    /// no lock and no shared count while a per-thread debt slot is free.
    #[inline]
    pub(crate) fn with<R>(
        self: &Arc<Self>,
        f: impl FnOnce(&LoadedTable) -> Result<R>,
    ) -> Result<R> {
        if let Some(t) = self.pin.get() {
            return f(t);
        }
        self.with_unpinned(f)
    }

    /// [`TableHandle::with`] for a table that is not pinned: kept out of
    /// line, off the pinned path.
    ///
    /// On a shell that may be promoted ([`TableCache::may_promote`]), `f` runs
    /// on the shell (paged), then this thread promotes it, so the next access
    /// finds it Full, if it fits once replaced tables have made way
    /// ([`TableCache::make_way`]). A read that failed does not promote.
    #[inline(never)]
    fn with_unpinned<R>(self: &Arc<Self>, f: impl FnOnce(&LoadedTable) -> Result<R>) -> Result<R> {
        let g = self.slot.load();
        if let Some(t) = g.as_ref() {
            t.touch();
            if t.table.is_shell()
                && let Some(c) = self.cache()
                && c.may_promote(self, t)
            {
                let shell = Arc::clone(t);
                drop(g);
                let r = f(&shell);
                if r.is_ok() && c.make_way(self, &shell) {
                    drop(c.promote(self, &shell));
                }
                return r;
            }
            return f(t);
        }
        drop(g);
        let t = self.table()?;
        f(&t)
    }

    /// `Db::stats`: the table if it is loaded now (pinned or in its slot);
    /// `None` if it is not. No load, no I/O and no reference bit.
    pub(crate) fn loaded(&self) -> Option<Arc<LoadedTable>> {
        if let Some(t) = self.pin.get() {
            return Some(Arc::clone(t));
        }
        self.home().slot.load_full()
    }

    /// [`LoadedTable::prefetch_filter`] if the table is loaded; nothing (no
    /// load, no reference bit) if it is not.
    #[inline]
    pub(crate) fn prefetch_filter(&self, hash: u64) {
        if let Some(t) = self.pin.get() {
            t.prefetch_filter(hash);
        } else if let Some(t) = self.slot.load().as_ref() {
            t.prefetch_filter(hash);
        }
    }

    /// The table's form and charges, if it is loaded (tests).
    pub(crate) fn charge_info(&self) -> Option<TableCharge> {
        let t = self.home().slot.load_full()?;
        Some(TableCharge {
            number: self.meta.number,
            form: if t.table.is_shell() {
                TableForm::Shell
            } else {
                TableForm::Full
            },
            // Its dictionaries' charge too.
            charge: t.charged().saturating_add(t.dict_charged()),
            wanted: t.wanted(),
            pinned: self.is_pinned(),
        })
    }

    /// The Full charge of the table, if it is loaded
    /// (`MemoryUsage::metadata_wanted`).
    pub(crate) fn wanted(&self) -> Option<u64> {
        self.home().slot.load().as_ref().map(|t| t.wanted())
    }

    /// Test hook: demotes the table if it is loaded Full and not pinned. No
    /// I/O.
    pub(crate) fn demote(&self) -> bool {
        self.cache().is_some_and(|c| c.demote(self.home()))
    }

    /// Test hook: promotes the table if it is a shell and F2 allows it, on
    /// this thread.
    pub(crate) fn promote(&self) -> bool {
        let h = self.home();
        let (Some(c), Some(t)) = (h.cache(), h.slot.load_full()) else {
            return false;
        };
        t.table.is_shell() && c.promote(h, &t).is_some()
    }

    /// The table's range-tombstone list, loading the table if it is not
    /// loaded; `None` for a table without one. The list is resident once the
    /// table is loaded, in either form, so this does no I/O beyond the load.
    /// The `Arc` keeps the list alive if the table is then evicted.
    #[inline]
    pub(crate) fn range_dels(self: &Arc<Self>) -> Result<Option<Arc<FragList>>> {
        if self.meta.rd.is_none() {
            return Ok(None);
        }
        if let Some(t) = self.pin.get() {
            return Ok(t.table.range_dels().cloned());
        }
        // A loaded table is read under its slot's guard: the list's count
        // is the only shared count written, not the table's too.
        if let Some(t) = self.slot.load().as_ref() {
            t.touch();
            return Ok(t.table.range_dels().cloned());
        }
        // Loaded as `table` loads (no promotion: a compaction's input or a
        // scan's level source takes only the list).
        Ok(self.table()?.table.range_dels().cloned())
    }

    /// The metadata bytes the table holds while its handle lives: its charge
    /// if it is pinned, else 0 (it can be evicted).
    pub(crate) fn pinned_bytes(&self) -> u64 {
        let t = self.is_pinned().then(|| self.loaded()).flatten();
        t.map_or(0, |t| t.charged())
    }

    /// [`LoadedTable::get`] through [`TableHandle::with`].
    #[inline]
    pub(crate) fn get<C: Table2Cache>(
        self: &Arc<Self>,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
    ) -> Result<Option<(ValueKind, Seq)>> {
        self.with(|t| t.get(key, hash, snapshot, cache, out))
    }
}

/// The fit checks against a lock-free growth. A fit check decides under the
/// cache lock and then charges, but a lock-free growth ([`Charge::try_grow`],
/// `MetaCharge::set`'s fast path) takes no lock: one landing between the
/// decision and the charge leaves both in, past what the check allowed. Each
/// test runs that growth by hand at [`budget::seam`], which the check must
/// reach between its decision and its charge (or inside a compare-and-swap
/// that makes them one step).
#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::path::Path;
    use std::rc::Rc;

    use super::*;
    use crate::budget::Limits;
    use crate::fs::SimFs;
    use crate::table2::{FileSink, Footer, Table2Builder, Table2Options};

    fn cache_with(limit: u64) -> (Arc<Ledger>, Arc<TableCache>) {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        cache_on(fs, limit)
    }

    fn cache_on(fs: Arc<dyn Fs>, limit: u64) -> (Arc<Ledger>, Arc<TableCache>) {
        let ledger = Arc::new(Ledger::new(Limits {
            budget: 1 << 40,
            memtables: 1 << 30,
            block_cache: 0,
            background: 1 << 30,
            metadata: limit,
        }));
        let cache = TableCache::new(fs, PathBuf::from("/t"), Arc::clone(&ledger), 64);
        (ledger, cache)
    }

    /// (whether the seam was reached, whether the growth went in, its
    /// charge).
    type Growth = (
        Rc<Cell<bool>>,
        Rc<Cell<bool>>,
        Rc<std::cell::RefCell<Charge>>,
    );

    /// Another thread's lock-free growth to `bytes`, run at the next seam.
    fn grow_at_seam(cache: &Arc<TableCache>, bytes: u64) -> Growth {
        let ran = Rc::new(Cell::new(false));
        let grew = Rc::new(Cell::new(false));
        let other = Rc::new(std::cell::RefCell::new(Charge::new(
            &cache.ledger,
            budget::Kind::Metadata,
            0,
        )));
        let (r, g, o, c) = (
            Rc::clone(&ran),
            Rc::clone(&grew),
            Rc::clone(&other),
            Arc::clone(cache),
        );
        budget::at_seam(move || {
            r.set(true);
            let limit = c.ledger.limits.metadata;
            g.set(o.borrow_mut().try_grow(bytes, limit, &c.pending));
        });
        (ran, grew, other)
    }

    /// F1's check (`charge_if_fits`) with `held` bytes already charged
    /// elsewhere and `charge` at `from`: charges `bytes` with `reserve`
    /// left over while another thread grows by `grow` lock-free.
    fn race_charge_if_fits(from: u64, bytes: u64, reserve: u64, held: u64, grow: u64) {
        const LIMIT: u64 = 1_000;
        let (ledger, cache) = cache_with(LIMIT);
        let _held = Charge::new(&ledger, budget::Kind::Metadata, held);
        let mut charge = MetaCharge::in_cache(&cache);
        if from > 0 {
            assert!(cache.charge_if_fits(&mut charge, from, 0), "fixture");
        }
        // Fixture: each alone fits; both together do not.
        let before = ledger.live().2;
        assert_eq!(before, held + from);
        assert!(
            before - from + bytes + reserve <= LIMIT,
            "fixture: the charge alone fits"
        );
        assert!(before + grow <= LIMIT, "fixture: the growth alone fits");
        assert!(
            before - from + bytes + grow > LIMIT,
            "fixture: both do not fit"
        );
        let (ran, grew, other) = grow_at_seam(&cache, grow);
        let fitted = cache.charge_if_fits(&mut charge, bytes, reserve);
        let live = ledger.live().2;
        assert!(
            ran.get(),
            "the seam was never reached between charge_if_fits's decision and its charge"
        );
        assert!(
            live <= LIMIT,
            "the metadata share ends {} B over its limit of {LIMIT} B: charge_if_fits \
             decided {bytes} B fit (reserve {reserve}), then charged them on top of a \
             lock-free growth of {grow} B that took the room (fitted {fitted}, grew {})",
            live - LIMIT,
            grew.get()
        );
        assert!(
            !(fitted && grew.get()),
            "both the fit and the lock-free growth went in"
        );
        drop(other);
        drop(charge);
    }

    /// Case 1, the load's estimate (`LoadedTable::load`): a fresh charge,
    /// with a reserve for the tables not loaded yet.
    #[test]
    fn charge_if_fits_refuses_room_a_lock_free_growth_took() {
        race_charge_if_fits(0, 400, 100, 300, 350);
    }

    /// Case 1, the load's exact charge: the charge already holds the estimate
    /// and grows to the exact bytes.
    #[test]
    fn charge_if_fits_exact_refuses_room_a_lock_free_growth_took() {
        race_charge_if_fits(200, 500, 0, 300, 300);
    }

    /// A table v2 of `n` keys written to `/t` on `fs`: its manifest
    /// record, page count and footer.
    fn write_table(fs: &Arc<dyn Fs>, number: u64, n: u64) -> (TableMeta, u32, Footer) {
        let identity = ObjectIdentity {
            store_uuid: [0x50; 16],
            origin_shard: 0,
            object_id: number,
            nonce: 0x0050_0050,
        };
        let sink = FileSink::create(fs, &table_path(Path::new("/t"), number)).unwrap();
        let mut b = Table2Builder::new(sink, Table2Options::default(), identity).unwrap();
        for i in 0..n {
            b.add(
                format!("key{i:08}").as_bytes(),
                i + 1,
                Kind::Value,
                &i.to_le_bytes(),
            )
            .unwrap();
        }
        let (_, meta) = b.finish().unwrap();
        let f = meta.footer.clone();
        (
            TableMeta {
                number,
                size: u64::from(meta.pages) * PAGE_SIZE as u64,
                smallest: f.smallest.clone(),
                largest: f.largest.clone(),
                min_seq: f.min_seq,
                max_seq: f.max_seq,
                entries: f.entries,
                nonce: identity.nonce,
                store_uuid: identity.store_uuid,
                origin_shard: identity.origin_shard,
                rd: None,
            },
            meta.pages,
            f,
        )
    }

    /// Case 2, F2's promotion: `promotion_fits` decides under the lock,
    /// then the shell's `wanted` is charged. A lock-free growth that lands
    /// between them takes the room the decision counted on; the promotion
    /// then charges its estimate on top and reads the region with the
    /// share over its limit by more than F2's allowance (the shell's own
    /// charge, less the margin). Either the promotion is refused or the
    /// growth is; never both in.
    #[test]
    fn promotion_refuses_room_a_lock_free_growth_took() {
        // The limit from the table's own estimate: twice it.
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, footer) = write_table(&fs, 7, 5_000);
        let wanted = full_estimate(&footer, pages);
        let limit = 2 * wanted;
        let (ledger, cache) = cache_on(fs, limit);
        // Loaded as a shell: the share is full while it loads.
        let blocker = Charge::new(&ledger, budget::Kind::Metadata, limit);
        let h = cache.handle(meta, false);
        let shell = h.table().unwrap();
        assert!(shell.table.is_shell(), "fixture: loaded as a shell");
        drop(blocker);
        let s = shell.charged();
        assert_eq!(shell.wanted(), wanted, "fixture: wanted is the estimate");
        let margin = limit / PROMOTION_MARGIN;
        let live0 = ledger.live().2;
        assert_eq!(live0, s, "fixture: the shell alone is charged");
        assert!(cache.promotion_fits(&shell), "fixture: the promotion fits");
        let grow = limit - live0;
        assert!(wanted + margin > s, "fixture: both exceed F2's allowance");
        let loads = cache.forms.full_loads.load(Ordering::Relaxed);
        let (ran, grew, other) = grow_at_seam(&cache, grow);
        let promoted = cache.promote(&h, &shell).is_some();
        let read = cache.forms.full_loads.load(Ordering::Relaxed) > loads;
        assert!(
            ran.get(),
            "the seam was never reached between the promotion's decision and its charge"
        );
        assert!(
            !(grew.get() && read),
            "the promotion charged its estimate of {wanted} B on top of a lock-free growth \
             of {grow} B that took its room: while the region was read the metadata share \
             was {} B, {} B over its limit of {limit} B (F2 allows {} B: the shell's \
             charge less the margin); promoted {promoted}",
            live0 + grow + wanted,
            live0 + grow + wanted - limit,
            s.saturating_sub(margin),
        );
        assert!(ledger.live().2 <= limit, "the share ends over its limit");
        drop(other);
    }

    /// A demotion that makes room must not push the metadata share over its
    /// limit, not even for a moment, while something could be evicted
    /// (`Charge::grow_locked`'s rule). The bug would be to charge the new
    /// shell (`LoadedTable::around`, `MetaCharge::set_raw`) while the Full
    /// table's charge is still live, released only when the old table drops
    /// after the swap: for that moment `live` was the Full charge plus the
    /// shell's, over the limit, with the table itself (a shell) still
    /// evictable.
    ///
    /// The reproduction: one table of 5,000 keys loaded Full;
    /// the limit its estimate plus half a shell; a growth of one shell's
    /// charge makes room by demoting it. Every addition to the share on
    /// this thread is sampled (`budget::take_metadata_peak`).
    #[test]
    fn demotion_never_shows_the_share_over_its_limit() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, _) = write_table(&fs, 9, 5_000);
        // A probe at an unlimited share: the Full charge, its estimate,
        // and what a demotion's shell of it charges.
        let (est, exact, shell) = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            assert!(!t.table.is_shell(), "fixture: the probe loads Full");
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            (
                full_estimate(t.table.footer(), pages),
                t.charged(),
                metadata_bytes_of(&s),
            )
        };
        let limit = est + shell / 2;
        assert!(exact <= limit, "fixture: Full fits ({exact} of {limit})");
        assert!(exact + shell > limit, "fixture: the growth needs room");
        assert!(2 * shell <= limit, "fixture: a demotion makes the room");
        let (ledger, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, false);
        let t = h.table().unwrap();
        assert!(!t.table.is_shell(), "fixture: loaded Full");
        assert!(h.pin.get().is_none(), "fixture: not pinned");
        assert_eq!(t.charged(), exact, "fixture: the Full charge");
        drop(t);
        assert_eq!(
            ledger.live().2,
            exact,
            "fixture: the table alone is charged"
        );
        let demotions = cache.forms.demotions.load(Ordering::Relaxed);
        budget::take_metadata_peak();
        let mut grow = MetaCharge::in_cache(&cache);
        grow.set(shell);
        let peak = budget::take_metadata_peak();
        assert_eq!(
            cache.forms.demotions.load(Ordering::Relaxed) - demotions,
            1,
            "fixture: the growth made room by demoting the table"
        );
        assert!(
            h.table().unwrap().table.is_shell(),
            "fixture: the table is a shell after the demotion"
        );
        assert!(
            peak <= limit,
            "the metadata share was {peak} B inside the demotion, {} B over its limit of \
             {limit} B, with the table (Full {exact} B, shell {shell} B) still evictable: \
             the shell was charged before the Full charge was released",
            peak - limit
        );
        assert!(ledger.live().2 <= limit, "the share ends over its limit");
        assert_eq!(ledger.live().2, 2 * shell, "the shell and the growth");
        drop(grow);
    }

    /// Fix round (the other `around`-style charge): a promotion charges the
    /// Full table while its shell is still charged (the shell serves reads
    /// until the swap, so it cannot be released first). F2's fit counts the
    /// shell's charge as free, so with a shell charge above `limit / 16` the
    /// two together would pass the limit while the region was read, with other
    /// tables still evictable. The promotion must fit with both charged: every
    /// addition on this thread is sampled (`budget::take_metadata_peak`).
    #[test]
    fn promotion_never_shows_the_share_over_its_limit() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, footer) = write_table(&fs, 11, 5_000);
        let wanted = full_estimate(&footer, pages);
        let (exact, shell) = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            assert!(!t.table.is_shell(), "fixture: the probe loads Full");
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            (t.charged(), metadata_bytes_of(&s))
        };
        // F2's margin leaves the Full charge room, counting the shell's
        // charge as free; the two together do not fit.
        let limit = wanted.max(exact) * PROMOTION_MARGIN / (PROMOTION_MARGIN - 1) + 64;
        assert!(
            wanted.max(exact) + limit / PROMOTION_MARGIN <= limit,
            "fixture: F2's margin is left"
        );
        assert!(exact + shell > limit, "fixture: both together do not fit");
        let (ledger, cache) = cache_on(fs, limit);
        let blocker = Charge::new(&ledger, budget::Kind::Metadata, limit);
        let h = cache.handle(meta, false);
        let t = h.table().unwrap();
        assert!(t.table.is_shell(), "fixture: loaded as a shell");
        drop(blocker);
        assert_eq!(t.charged(), shell, "fixture: the shell's charge");
        assert_eq!(
            ledger.live().2,
            shell,
            "fixture: the shell alone is charged"
        );
        budget::take_metadata_peak();
        let promoted = cache.promote(&h, &t).is_some();
        let peak = budget::take_metadata_peak();
        assert!(
            peak <= limit,
            "the metadata share was {peak} B inside the promotion, {} B over its limit of \
             {limit} B (Full {exact} B charged on top of the shell's {shell} B); promoted \
             {promoted}",
            peak - limit
        );
        drop(t);
        assert!(ledger.live().2 <= limit, "the share ends over its limit");
    }

    /// Fix round: a demotion of a Full table a reader still holds releases
    /// nothing while it is held. Its bytes stay live and are counted as
    /// pending (so room-making does not evict more in their place) until the
    /// last holder drops it, then they leave both counts.
    #[test]
    fn demotion_of_a_held_table_keeps_its_bytes_pending() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, _) = write_table(&fs, 13, 5_000);
        let (est, exact, shell) = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            (
                full_estimate(t.table.footer(), pages),
                t.charged(),
                metadata_bytes_of(&s),
            )
        };
        let limit = est + shell / 2;
        let (ledger, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, false);
        let held = h.table().unwrap();
        assert!(!held.table.is_shell(), "fixture: loaded Full");
        assert_eq!(held.charged(), exact, "fixture: the Full charge");
        let demotions = cache.forms.demotions.load(Ordering::Relaxed);
        let mut grow = MetaCharge::in_cache(&cache);
        grow.set(shell);
        assert_eq!(
            cache.forms.demotions.load(Ordering::Relaxed) - demotions,
            1,
            "the growth demoted the held table"
        );
        assert!(
            h.table().unwrap().table.is_shell(),
            "the slot holds the shell"
        );
        assert_eq!(
            cache.pending.load(Ordering::SeqCst),
            exact,
            "the held Full table's bytes are pending"
        );
        assert_eq!(
            ledger.live().2,
            exact + 2 * shell,
            "the held Full table, its shell and the growth are live"
        );
        drop(held);
        assert_eq!(cache.pending.load(Ordering::SeqCst), 0, "nothing pending");
        assert_eq!(ledger.live().2, 2 * shell, "the shell and the growth");
        drop(grow);
    }
    /// A carry's borrow makes room by demoting an idle unpinned table, the
    /// share never over its limit at any addition; a table a reader holds and
    /// a pinned (L0) table are left alone, and the borrow then takes only what
    /// fits, counting nothing pending as freed.
    #[test]
    fn carry_borrow_evicts_only_idle_unpinned_tables() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, _) = write_table(&fs, 15, 5_000);
        let (est, exact, shell) = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            (
                full_estimate(t.table.footer(), pages),
                t.charged(),
                metadata_bytes_of(&s),
            )
        };
        let limit = est + shell / 2;
        assert!(exact <= limit, "fixture: Full fits ({exact} of {limit})");
        assert!(exact + shell > limit, "fixture: the borrow needs room");
        assert!(2 * shell <= limit, "fixture: a demotion makes the room");

        // Idle and unpinned: demoted, the whole borrow charged.
        let (ledger, cache) = cache_on(Arc::clone(&fs), limit);
        let h = cache.handle(meta.clone(), false);
        let t = h.table().unwrap();
        assert!(!t.table.is_shell(), "fixture: loaded Full");
        assert!(h.pin.get().is_none(), "fixture: not pinned");
        drop(t);
        let mut c = Charge::new(&ledger, budget::Kind::Metadata, 0);
        budget::take_metadata_peak();
        let got = cache.borrow_evicting(&mut c, 0, shell, limit);
        let peak = budget::take_metadata_peak();
        assert_eq!(got, shell, "the borrow fits once the table is demoted");
        assert_eq!(cache.forms.demotions.load(Ordering::Relaxed), 1);
        assert!(h.table().unwrap().table.is_shell(), "demoted to a shell");
        assert!(peak <= limit, "the share reached {peak} B of {limit} B");
        assert_eq!(ledger.live().2, 2 * shell, "the shell and the borrow");
        drop(c);
        drop(h);

        // Held by a reader: left alone; the borrow takes what fits.
        let (ledger, cache) = cache_on(Arc::clone(&fs), limit);
        let h = cache.handle(meta.clone(), false);
        let held = h.table().unwrap();
        assert!(!held.table.is_shell() && h.pin.get().is_none(), "fixture");
        let mut c = Charge::new(&ledger, budget::Kind::Metadata, 0);
        let got = cache.borrow_evicting(&mut c, 0, shell, limit);
        assert_eq!(got, limit - exact, "only the unused bytes");
        assert_eq!(cache.forms.demotions.load(Ordering::Relaxed), 0);
        assert_eq!(cache.pending.load(Ordering::SeqCst), 0, "nothing pending");
        assert!(ledger.live().2 <= limit);
        drop(c);
        drop(held);
        drop(h);

        // Pinned (an L0 table): left alone.
        let (ledger, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, true);
        let t = h.table().unwrap();
        assert!(h.pin.get().is_some(), "fixture: pinned");
        drop(t);
        let mut c = Charge::new(&ledger, budget::Kind::Metadata, 0);
        let got = cache.borrow_evicting(&mut c, 0, shell, limit);
        assert_eq!(got, limit - exact, "only the unused bytes");
        assert_eq!(cache.forms.demotions.load(Ordering::Relaxed), 0);
        assert_eq!(cache.forms.shell_evictions.load(Ordering::Relaxed), 0);
        assert!(ledger.live().2 <= limit);
    }

    /// `idle_bytes` counts an unpinned resident only while nobody holds it: 0
    /// while a reader holds it, its whole charge once the reader lets go (no
    /// demotion or eviction needed), and never a pinned table; the walk stops
    /// once it reaches `enough`.
    #[test]
    fn idle_bytes_counts_a_resident_once_its_reader_lets_go() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, pages, _) = write_table(&fs, 19, 5_000);
        // A share the table loads into Full but not pinned (as in
        // `carry_borrow_evicts_only_idle_unpinned_tables`).
        let limit = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            full_estimate(t.table.footer(), pages) + metadata_bytes_of(&s) / 2
        };
        let (_, cache) = cache_on(Arc::clone(&fs), limit);
        let h = cache.handle(meta.clone(), false);
        let held = h.table().unwrap();
        assert!(h.pin.get().is_none(), "fixture: not pinned");
        let charge = held.charged();
        assert!(charge > 0, "fixture: charged");
        assert_eq!(cache.idle_bytes(u64::MAX), 0, "held by a reader");
        let demotions = cache.forms.demotions.load(Ordering::Relaxed);
        drop(held);
        assert_eq!(cache.idle_bytes(u64::MAX), charge, "the reader let go");
        assert_eq!(cache.idle_bytes(0), 0, "enough reached at once");
        assert_eq!(
            cache.forms.demotions.load(Ordering::Relaxed),
            demotions,
            "counted with no demotion"
        );
        drop(h);

        // Pinned (an L0 table): never idle room.
        let (_, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, true);
        drop(h.table().unwrap());
        assert!(h.pin.get().is_some(), "fixture: pinned");
        assert_eq!(cache.idle_bytes(u64::MAX), 0, "a pinned table");
    }

    /// With pending bytes in the share (a held Full table demoted, its bytes
    /// freed only when its holder drops it), `borrow_evicting` never counts
    /// them as freed. The share has `x` unused bytes and nothing idle to evict
    /// (the shell is held too); the borrow wants `2x`. Between its fit and its
    /// charge a lock-free growth elsewhere takes the `x` bytes: the borrow's
    /// checked growth must then fail and the borrow take nothing, the share
    /// never over its limit. Counting the pending bytes as freed would charge
    /// `x` on top, `x` past the limit.
    #[test]
    fn carry_borrow_never_counts_pending_as_freed() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, _, _) = write_table(&fs, 17, 5_000);
        let (exact, shell) = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
            let h = probe.handle(meta.clone(), false);
            let t = h.table().unwrap();
            let s = t
                .table
                .demoted(Arc::clone(&probe.meta_pages), t.charged())
                .unwrap();
            (t.charged(), metadata_bytes_of(&s))
        };
        let x = shell;
        assert!(
            x > 0 && x < exact,
            "fixture: {x} B of room, {exact} B pending"
        );
        let limit = exact + shell + x;
        let (ledger, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, false);
        let held = h.table().unwrap();
        assert!(!held.table.is_shell() && h.pin.get().is_none(), "fixture");
        assert_eq!(held.charged(), exact, "fixture: the Full charge");
        // A growth past the room demotes the held table: its bytes pending.
        let mut grow = MetaCharge::in_cache(&cache);
        grow.set(shell + x + 1);
        let sh = h.table().unwrap();
        assert!(sh.table.is_shell(), "fixture: the held table was demoted");
        assert_eq!(
            cache.pending.load(Ordering::SeqCst),
            exact,
            "fixture: the held Full table's bytes are pending"
        );
        drop(grow);
        assert_eq!(
            ledger.live().2,
            limit - x,
            "fixture: the held Full table and the held shell; {x} B unused"
        );

        // The lock-free growth runs at the third seam: the first fit's,
        // then the one before the room is measured, then the charge's.
        let ran = Rc::new(Cell::new(false));
        let other = Rc::new(std::cell::RefCell::new(Charge::new(
            &ledger,
            budget::Kind::Metadata,
            0,
        )));
        let (r, o) = (Rc::clone(&ran), Rc::clone(&other));
        budget::at_seam(move || {
            budget::at_seam(move || {
                budget::at_seam(move || {
                    let none = AtomicU64::new(0);
                    r.set(o.borrow_mut().try_grow(x, limit, &none));
                });
            });
        });
        let mut c = Charge::new(&ledger, budget::Kind::Metadata, 0);
        budget::take_metadata_peak();
        let got = cache.borrow_evicting(&mut c, 0, 2 * x, limit);
        let peak = budget::take_metadata_peak();
        let live = ledger.live().2;
        assert!(
            ran.get(),
            "fixture: the lock-free growth took the room between the fit and the charge"
        );
        assert_eq!(
            got, 0,
            "the room went to the lock-free growth; the {exact} B pending are not freed yet, \
             so the borrow takes nothing (it took {got} B, the share {live} B of {limit} B)"
        );
        assert!(
            live <= limit && peak <= limit,
            "the share holds {live} B (peak {peak} B), over its {limit} B limit"
        );
        assert_eq!(cache.pending.load(Ordering::SeqCst), exact, "still pending");
        assert_eq!(cache.forms.shell_evictions.load(Ordering::Relaxed), 0);
        drop(c);
        drop(other);
        drop(sh);
        drop(held);
        assert_eq!(cache.pending.load(Ordering::SeqCst), 0, "nothing pending");
        drop(h);
    }

    /// The pin of an L0 table goes with its pinning handle, though an old
    /// reader still names the table: a growth then demotes it, the charge stays
    /// exact, and the reader's next read loads it, never pinned again.
    #[test]
    fn a_replaced_table_is_evicted_under_an_old_reader() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, _, _) = write_table(&fs, 21, 5_000);
        // Roomy: a table below L0 would be pinned as it loads.
        let limit = 64 << 20;
        let (ledger, cache) = cache_on(fs, limit);
        let h = cache.handle(meta, true);
        let old = Arc::clone(h.unpinned());
        // The old reader loads it first; it is pinned all the same.
        let full = old.table().unwrap().charged();
        h.table().unwrap();
        assert!(!cache.demote(&old) && cache.stats().pinned == 1);
        assert_eq!((h.pinned_bytes(), ledger.live().2), (full, full));

        let waits = [Arc::downgrade(h.unpinned())];
        drop(h);
        assert_eq!((cache.stats().pinned, old.pinned_bytes()), (0, 0));
        assert_eq!(cache.idle_bytes(u64::MAX), full, "loaded, and evictable");
        assert!(!cache.wait_unreferenced(&waits, || true), "still named");

        let mut grow = MetaCharge::in_cache(&cache);
        grow.set(limit - full + 1);
        let shell = old.loaded().unwrap();
        assert!(shell.table.is_shell(), "demoted");
        assert_eq!(ledger.live().2, limit - full + 1 + shell.charged());
        drop(shell);
        assert!(cache.evict_shell(&mut cache.lock(), false));
        assert_eq!(ledger.live().2, limit - full + 1);
        drop(grow);

        assert_eq!(old.table().unwrap().charged(), full, "loaded again");
        assert_eq!((cache.stats().pinned, ledger.live().2), (0, full));
        drop(old);
        assert!(cache.wait_unreferenced(&waits, || false));
        assert_eq!((cache.stats().full, ledger.live().2), (0, 0));
    }

    /// A shell evicted under a get's guard, which no reference count shows
    /// before the swap: its bytes count as pending, so no other goes for them.
    #[test]
    fn a_shell_evicted_under_a_guard_is_pending() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, _, _) = write_table(&fs, 23, 5_000);
        let (ledger, cache) = cache_on(fs, 1);
        let h = cache.handle(meta, false);
        let bytes = h.table().unwrap().charged();
        let guard = h.slot.load();
        assert!(guard.as_ref().unwrap().table.is_shell(), "fixture");
        guard.as_ref().unwrap().take_used();
        assert!(cache.evict_shell(&mut cache.lock(), false));
        assert_eq!(cache.pending.load(Ordering::SeqCst), bytes);
        assert_eq!(ledger.live().2, bytes);
        drop(guard);
        assert_eq!(cache.pending.load(Ordering::SeqCst), 0);
        assert_eq!(ledger.live().2, 0);
    }

    /// With the share over its limit by bytes no eviction frees, a growth keeps
    /// a shell within the shells' part, and evicts it once a dictionary takes
    /// the part over. The count of their bytes returns to 0.
    #[test]
    fn a_dictionary_counts_toward_the_shells_part() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let (meta, _, _) = write_table(&fs, 15, 5_000);
        let shell = {
            let (_, probe) = cache_on(Arc::clone(&fs), 1);
            let h = probe.handle(meta.clone(), false);
            h.table().unwrap().charged()
        };
        let part = shell + 1_000;
        let limit = part * SHELL_PART;
        let (ledger, cache) = cache_on(fs, limit);
        let _held = Charge::new(&ledger, budget::Kind::Metadata, 2 * limit);
        let count = || cache.shell_bytes.load(Ordering::SeqCst);
        let h = cache.handle(meta, false);
        assert!(h.table().unwrap().table.is_shell(), "fixture");
        assert_eq!(count(), shell);
        let mut other = MetaCharge::in_cache(&cache);
        other.set(100);
        other.set(200);
        assert!(h.slot.load().is_some(), "within the part: kept");
        let mut dict = MetaCharge::in_cache(&cache);
        dict.set(2_000);
        dict.count_as_shell();
        assert_eq!(count(), shell + 2_000);
        other.set(300);
        assert!(h.slot.load().is_none(), "past the part: evicted");
        assert_eq!(count(), 2_000);
        dict.mark_pending();
        assert_eq!(count(), 0, "pending bytes are counted there only");
        drop(dict);
        assert_eq!((count(), cache.pending.load(Ordering::SeqCst)), (0, 0));
        assert_eq!(ledger.live().2, 2 * limit + 300);
    }

    /// Tables 31.. of 20,000 keys each in a cache whose share holds `full` of them
    /// Full and three quarters of one more, F2's margin aside; and a Full charge.
    fn share_of(tables: u64, full: u64) -> (Arc<Ledger>, Arc<TableCache>, Vec<TableMeta>, u64) {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("/t")).unwrap();
        let metas: Vec<_> = (0..tables)
            .map(|i| write_table(&fs, 31 + i, 20_000).0)
            .collect();
        let (_, probe) = cache_on(Arc::clone(&fs), 1 << 40);
        let one = probe
            .handle(metas[0].clone(), false)
            .table()
            .unwrap()
            .charged();
        let room = full * one + 3 * one / 4;
        let limit = room * PROMOTION_MARGIN / (PROMOTION_MARGIN - 1);
        let (ledger, cache) = cache_on(fs, limit);
        (ledger, cache, metas, one)
    }

    /// As a compaction that an old iterator outlives.
    fn defer(h: &Arc<TableHandle>) {
        DeferredTables::default().push(vec![vec![h.meta.number]], 1, vec![Arc::downgrade(h)]);
    }

    fn is_shell(h: &Arc<TableHandle>) -> bool {
        h.loaded().unwrap().table.is_shell()
    }

    fn get(h: &Arc<TableHandle>) {
        h.with(|_| Ok(())).unwrap();
    }

    /// A get on a current shell demotes a replaced table, of L0 and of below,
    /// and is Full from then on. The replaced one's reader gets its shell, takes
    /// nothing back, and nothing changes form again, however often both read.
    #[test]
    fn a_replaced_table_makes_way_once() {
        for l0 in [true, false] {
            let (ledger, cache, metas, _) = share_of(2, 1);
            let limit = ledger.limits.metadata;
            let h = cache.handle(metas[0].clone(), l0);
            assert!(!h.table().unwrap().table.is_shell(), "fixture");
            let old = Arc::clone(h.unpinned());
            let now = cache.handle(metas[1].clone(), false);
            get(&now);
            get(&now);
            assert!(is_shell(&now) && !is_shell(&old), "both current: {l0}");
            assert_eq!(cache.replaced_idle.load(Ordering::Relaxed), 0);
            if !l0 {
                defer(&h);
            }
            drop(h);
            budget::take_metadata_peak();
            get(&now);
            assert!(
                budget::take_metadata_peak() <= limit,
                "never past the share"
            );
            assert!(!is_shell(&now) && is_shell(&old), "l0 {l0}");
            for _ in 0..10 {
                assert!(old.table().unwrap().table.is_shell());
                get(&old);
                get(&now);
            }
            let s = cache.stats();
            assert_eq!((s.promotions, s.demotions, s.opened), (1, 1, 2), "l0 {l0}");
            assert!(ledger.live().2 <= limit && s.pinned == 0);

            // Evicted, it loads into the room there is: a shell, not pinned.
            assert!(cache.evict_shell(&mut cache.lock(), false));
            assert!(old.table().unwrap().table.is_shell() && !is_shell(&now));
            // With the current one gone, it is Full again, and gives way again.
            let gone = now.meta.clone();
            drop(now);
            assert!(cache.unload(&old));
            assert!(!old.table().unwrap().table.is_shell() && old.pin.get().is_none());
            let now = cache.handle(gone, false);
            get(&now);
            get(&now);
            assert!(!is_shell(&now) && is_shell(&old));
            assert!(ledger.live().2 <= limit);
            drop((now, old));
            assert_eq!(ledger.live().2, 0);
        }
    }

    /// Two current tables with room for one: neither makes way.
    #[test]
    fn current_tables_do_not_make_way() {
        let (_, cache, metas, _) = share_of(3, 1);
        let hs: Vec<_> = metas.into_iter().map(|m| cache.handle(m, false)).collect();
        for _ in 0..10 {
            hs.iter().for_each(get);
        }
        let s = cache.stats();
        assert_eq!((s.full, s.promotions, s.demotions), (1, 0, 0));
        assert_eq!(cache.replaced_idle.load(Ordering::Relaxed), 0, "no walk");
    }

    /// A replaced table a reader holds stays, and so does an idle one that would
    /// not free enough. The walk that found so is the only one until another
    /// table is replaced.
    #[test]
    fn a_held_replaced_table_does_not_make_way() {
        let (ledger, cache, metas, one) = share_of(4, 2);
        let limit = ledger.limits.metadata;
        let hs: Vec<_> = metas.into_iter().map(|m| cache.handle(m, false)).collect();
        let (old, now, other) = (&hs[0], &hs[1], &hs[2]);
        let reader = old.table().unwrap();
        other.table().unwrap();
        get(now);
        assert!(
            !is_shell(old) && !is_shell(other) && is_shell(now),
            "fixture"
        );
        defer(old);
        assert!(cache.may_promote(now, &now.loaded().unwrap()));
        for _ in 0..10 {
            get(now);
        }
        assert!(is_shell(now) && !is_shell(old) && !is_shell(other));
        assert_eq!(cache.replaced_idle.load(Ordering::Relaxed), 0);
        assert!(!cache.may_promote(now, &now.loaded().unwrap()), "no walk");
        assert_eq!(cache.stats().demotions, 0);

        // The reader lets go; the next table replaced makes both count.
        assert_eq!(reader.charged(), one);
        drop(reader);
        defer(&hs[3]);
        // More is missing than the one table frees: it stays Full.
        let more = Charge::new(&ledger, budget::Kind::Metadata, 4 * one / 5);
        get(now);
        assert!(is_shell(now) && !is_shell(old));
        assert_eq!(cache.stats().demotions, 0);
        drop(more);
        get(now);
        assert!(!is_shell(now) && is_shell(old) && !is_shell(other));
        assert!(ledger.live().2 <= limit);
    }

    /// `TableDicts::mark_pending` counts the entry's charge and every loaded
    /// slot's charge as pending, each once; a slot not loaded yet or kept as
    /// `Bad` adds nothing.
    #[test]
    fn table_dicts_mark_pending_counts_every_loaded_slot_once() {
        let (_ledger, cache) = cache_with(1 << 30);
        let charged = |bytes: u64| {
            let mut c = MetaCharge::in_cache(&cache);
            c.set(bytes);
            c
        };
        let d = TableDicts {
            slots: (0..4).map(|_| OnceLock::new()).collect(),
            charge: charged(100),
        };
        let dict = |n: usize| crate::compress::TableDict::new(&vec![7u8; n]).unwrap();
        d.slots[0]
            .set(SlotDict::Loaded {
                dict: dict(64),
                charge: charged(1_000),
            })
            .unwrap();
        d.slots[1].set(SlotDict::Bad("bad".to_owned())).unwrap();
        d.slots[3]
            .set(SlotDict::Loaded {
                dict: dict(64),
                charge: charged(20_000),
            })
            .unwrap();
        assert_eq!(d.charged(), 21_100, "fixture: the charges");
        assert_eq!(
            cache.pending.load(Ordering::SeqCst),
            0,
            "fixture: nothing pending"
        );
        d.mark_pending();
        assert_eq!(
            cache.pending.load(Ordering::SeqCst),
            21_100,
            "the entry's charge and both loaded slots' charges are pending"
        );
        d.mark_pending();
        assert_eq!(cache.pending.load(Ordering::SeqCst), 21_100, "each once");
        drop(d);
        assert_eq!(
            cache.pending.load(Ordering::SeqCst),
            0,
            "nothing pending once released"
        );
    }
}
