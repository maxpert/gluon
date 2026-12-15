//! The table cache (slice 029, `the design notes`,
//! MEM-2): bounded open table files and paged table metadata.
//!
//! # Identity and contents
//!
//! A version holds one [`TableHandle`] per table: what the manifest
//! records (number, key range, size, seqs, entries, nonce and origin) and
//! a slot for the table's contents, a [`LoadedTable`] (slice 040: an open
//! table v2, `Table2`: its filter and index pages, index level 0 and the
//! fence), loaded on first use through [`Fs`] (the footer page, then the
//! filter and index pages: 2 reads) and dropped when the cache evicts it.
//! A table has one handle for the life of the store session: versions
//! share it by `Arc`.
//!
//! A loaded table reads its pages through the block cache (4 KiB pages
//! keyed by table, logical page and class; `cache.rs`), and only on a
//! block-cache miss through its file, which sits in a slot of its own
//! ([`FileSlot`]): opened on demand, closed when the cache evicts it.
//!
//! # Two bounds
//!
//! - **Descriptors (hard).** At most `max_open_files` table files are open
//!   at any instant: the count [`TableCache::files`] covers every open
//!   table file and every open in progress, and an open first reserves its
//!   place. If the bound is reached, the least recently used idle,
//!   unpinned file is closed *before* the new one opens; if every unpinned
//!   open file is in use by a read, the opener waits until a read ends
//!   (`TableCache::read_done` wakes it). A file is in use only while a
//!   block read (or a table load) runs through it, never while the reader
//!   waits for anything, and at most half the places are pinned, so a
//!   waiter always gets a place: no read ever fails or exceeds the bound
//!   for want of a descriptor.
//! - **Metadata bytes (soft).** Every loaded table is charged to slice
//!   028's metadata share (`LoadedTable::metadata_bytes`). (Slice 040: a
//!   table v2 builder charges everything it buffers, the index entries
//!   and filter hashes included, to the background share.) Every charge
//!   that grows goes
//!   through [`MetaCharge::set`], which first evicts the least recently
//!   used unpinned table until the growth fits the share, under the cache
//!   lock, so `metadata.live` never passes the limit while something could
//!   be evicted. Pinned tables (below) are never evicted. A table a read
//!   or compaction holds by `Arc` is evicted only when no idle one is
//!   left: it leaves its slot, and its bytes stay live (and `over` set)
//!   until its last holder drops it, which frees them with no further
//!   eviction (review fix 1). If pinned and held tables alone pass the
//!   share, `memory_usage().over` says so and nothing fails.
//!
//! # Pinned tables
//!
//! A table is pinned when it loads if it is in L0 (its metadata is loaded
//! at flush or open and kept until a compaction removes it), or if the
//! metadata share's live bytes, the new table's included, are at most
//! either
//! - a quarter of the limit (`PIN_FRACTION`), or
//! - the limit less a reserve: the metadata that L0, flushes and an L0
//!   compaction may still load, estimated as the new table's metadata per
//!   file byte times [`pin_reserve`] file bytes (review fix 2).
//!
//! A pinned table stays loaded until its handle drops (a compaction
//! removed it) and is read through a `OnceLock` with no reference count
//! and no reference bit. Pinned bytes are part of `live` at every pin, so
//! non-L0 pinned tables never take the reserve or, when the reserve is
//! larger, more than a quarter of the share: the rest stays for L0,
//! builders and evictable tables. A store whose metadata fits the share
//! less the reserve pins every table; a larger one pins what loaded first
//! and pages the rest. Pins are never undone. (Slice 029: a get through an
//! unpinned table's `ArcSwap` guard costs about 85 instructions more, and
//! about 2% of a cached get's time, `tests/table_cache_pin_bench.rs`. A
//! reserve without the compaction's outputs let `live` pass the share in
//! `table_cache_metadata`'s `Threads` run.)
//!
//! Eviction is CLOCK (second chance): an access sets the table's (or the
//! file's) reference bit with a relaxed store, only if clear; the hand
//! clears a set bit and passes, and evicts the first entry whose bit is
//! clear and that nobody holds. L0 files are evictable (their metadata is
//! not).
//!
//! # Pinned files
//!
//! Likewise a table file is pinned open when it opens while fewer than
//! half of `max_open_files` are pinned: it is never evicted, closes only
//! when its table's metadata is evicted or the table removed, and a block
//! read goes through it with no guard and no wake check. The other half of
//! the places always rotates, so an opener waits only for reads in
//! progress (`max_open_files` is at least 4). With the derived bound
//! (64 to 65,536) a store of fewer than half that many tables keeps every
//! file open, as RocksDB does with `max_open_files = -1`.
//!
//! # The hot path
//!
//! A point read pins the super version (one `ArcSwap` load, as before),
//! then per probed table reads the handle's pin (one load). An unpinned
//! table is read through the handle's slot instead (one `ArcSwap` load, no
//! lock, no shared reference count while a per-thread debt slot is free),
//! setting its reference bit if clear. A block-cache hit never touches
//! the file; a miss reads through the file slot's `ArcSwap` guard, with no
//! reference count either. Only a table or a file not open takes the
//! cache lock.
//!
//! # Deleting tables
//!
//! A compaction deletes its inputs only after the manifest edit that drops
//! them is synced (unchanged), and only once no reader holds them: no
//! version and no read holds a handle of theirs. A reader of an older
//! version (a scan, a get that pinned the version before the install)
//! holds the handles through that version, so the files it may still have
//! to reopen stay on disk until it is done; the descriptor bound can close
//! their files meanwhile. A table is closed when its handle and the last
//! read holding it are gone, and only then deleted.
//!
//! Slice 048a (long-lived read pins): a reader may hold a version across
//! calls (a `DbIter`, or the `VersionPin` test seam), so compaction must
//! not wait for readers while one lives.
//!
//! - **No long-lived pin live** (the store counts them): the compaction
//!   waits for its inputs' handles to drop
//!   ([`TableCache::wait_unreferenced`]), as since slice 029, then deletes
//!   them. Transient readers never wait for a compaction, so the wait ends.
//!   It also ends when the store is poisoned or shuts down (slice 030, F9):
//!   the compaction then leaves its inputs on disk, and the next open
//!   deletes them, since the synced edit names them in a `RemoveTable`
//!   (slice 026, rule (a)).
//! - **A long-lived pin live when the wait starts, or taken during it**:
//!   the compaction stops waiting and hands its inputs (their numbers and
//!   `Weak` handles) to the store's [`DeferredTables`], then returns. The
//!   wait's stop condition reads the pin count under the cache lock, and
//!   a new pin wakes the cache's waiters while a compaction waits, so no
//!   wakeup is lost.
//! - **The purge** (`Core::purge`) takes out every deferred compaction's
//!   inputs once none of their handles is alive
//!   ([`DeferredTables::take_unreferenced`]) and deletes them exactly as a
//!   compaction does: their cached pages erased, each file removed, one
//!   directory sync, then the manifest told they are gone
//!   (`ManifestWriter::tables_deleted`; until then every roll carries
//!   their proof). It runs at the end of every flush and compaction, in
//!   `run_background_once`, on the compaction worker when a long-lived pin
//!   drops (`Threads`), and in `close`. Dropping a pin does no I/O. A
//!   poisoned store purges nothing, and a crash or a `Drop` without
//!   `close` leaves the deferred inputs to the next open (rule (a)).
//!
//! With no long-lived pin ever live, the deferred list stays empty and a
//! compaction's waits, deletions and order of `Fs` calls are those of
//! slice 029.
//!
//! # Locks
//!
//! The cache lock is a leaf of the engine's lock order: it is taken under
//! the writer mutex or the state lock (a dropped version drops handles),
//! and no engine lock is taken under it. No I/O runs under it. Drops that
//! may run under it (an evicted table, file or handle) never take it again:
//! a thread-local mark says which cache's lock the thread holds
//! ([`TableCache::wake`]).

use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use arc_swap::ArcSwapOption;

use crate::budget::{self, Charge, Ledger};
use crate::cache::{Pages, SharedPages};
use crate::error::{Error, Result};
use crate::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};
use crate::key::{Kind, Seq};
use crate::manifest::TableMeta;
use crate::table::{SharedCache, table_path};
use crate::table2::{ObjectIdentity, PAGE_SIZE, Table2, Table2Cache, ValueKind};

/// Tables loaded while the metadata share's live bytes are at most
/// `limit / PIN_FRACTION` are pinned (see "Pinned tables" in the module
/// docs).
const PIN_FRACTION: u64 = 4;

/// The file bytes whose metadata a store's table cache keeps out of its
/// pins (see "Pinned tables" in the module docs): L0 at its stop trigger;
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

/// Counters of a store's table cache, for tests and measurement
/// ([`Db::table_cache_stats`](crate::Db::table_cache_stats)).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TableCacheStats {
    /// The effective `max_open_files`: `Options::max_open_files` if set,
    /// else the value derived from `RLIMIT_NOFILE` at open.
    pub max_open_files: u64,
    /// Tables the cache holds open now.
    pub open: u64,
    /// Tables opened since the store opened: each miss that read a
    /// table's footer, filter and index pages, counted once.
    pub opened: u64,
    /// Tables the cache closed to stay within a bound since the store
    /// opened.
    pub evicted: u64,
    /// Tables pinned now, L0's included (see "Pinned tables" in the
    /// module docs).
    pub pinned: u64,
}

// ---------------------------------------------------------------------------
// max_open_files

/// The smallest `Options::max_open_files` a store accepts (ruling 8): one
/// file for a read to go through, with room for the flush, the compaction
/// and a second reader.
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

/// The eviction orders, under the cache lock.
#[derive(Debug, Default)]
struct Rings {
    /// Tables whose metadata may be evicted (loaded, not L0), in CLOCK
    /// order. Entries whose handle is gone or not loaded are dropped when
    /// the hand reaches them.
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
/// and the files and loads in flight. See the module docs.
pub(crate) struct TableCache {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    /// The store's block cache of table v2 pages (slice 040), which every
    /// loaded table reads through.
    block_cache: Option<SharedPages>,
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

    /// The reader gap `g` its tables' point reads use (slice 044a,
    /// `Options::read_gap_pages`). Slice 046: live; each table holds this
    /// cell and reads it per operation, and the I/O gate stores the online
    /// `g` into it (`GatedFs::attach_gap`).
    read_gap: Arc<AtomicU8>,

    /// Bytes of tables evicted while held, still charged until their last
    /// holder drops them (see [`TableCache::evict_meta`]).
    pending: AtomicU64,
    /// Table files pinned open (see "Pinned files" in the module docs);
    /// changed under the lock, or when a pinned file closes.
    pinned_files: AtomicU64,
    /// Openers waiting for a file to go idle (see [`TableCache::read_done`]).
    waiters: AtomicU64,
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
        block_cache: Option<SharedPages>,
        ledger: Arc<Ledger>,
        max_open: u64,
    ) -> Arc<TableCache> {
        Arc::new(TableCache {
            fs,
            dir,
            block_cache,
            ledger,
            max_open,
            files: AtomicU64::new(0),
            opened: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
            pinned_files: AtomicU64::new(0),
            pending: AtomicU64::new(0),
            pinned_tables: AtomicU64::new(0),
            pin_reserve: AtomicU64::new(u64::MAX),
            read_gap: Arc::new(AtomicU8::new(
                crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
            )),
            waiters: AtomicU64::new(0),
            rings: Mutex::new(Rings::default()),
            cv: Condvar::new(),
        })
    }

    /// Sets the file bytes whose metadata pins leave room for
    /// ([`pin_reserve`]).
    pub(crate) fn set_pin_reserve(&self, file_bytes: u64) {
        self.pin_reserve.store(file_bytes, Ordering::Relaxed);
    }

    /// Sets the reader gap of the point reads of tables loaded from now on
    /// (slice 044a): the store sets it once, before any table loads.
    pub(crate) fn set_read_gap(&self, gap: u8) {
        self.read_gap.store(gap, Ordering::Relaxed);
    }

    /// The reader gap tables loaded now take.
    pub(crate) fn read_gap(&self) -> u8 {
        self.read_gap.load(Ordering::Relaxed)
    }

    /// The live gap's cell, shared with every table loaded (slice 046).
    pub(crate) fn read_gap_cell(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.read_gap)
    }

    /// Whether `t` (`h`'s table, just loaded and charged) is pinned (see
    /// "Pinned tables" in the module docs).
    fn pins(&self, h: &TableHandle, t: &LoadedTable) -> bool {
        if h.l0 {
            return true;
        }
        let limit = self.ledger.limits.metadata;
        let live = self.ledger.live().2;
        if live <= limit / PIN_FRACTION {
            return true;
        }
        // The reserve's metadata, at `t`'s metadata per file byte.
        let meta = u128::from(t.metadata_bytes());
        let reserve = u128::from(self.pin_reserve.load(Ordering::Relaxed)).saturating_mul(meta)
            / u128::from(h.meta.size.max(1));
        u128::from(live).saturating_add(reserve) <= u128::from(limit)
    }

    pub(crate) fn ledger(&self) -> &Arc<Ledger> {
        &self.ledger
    }

    pub(crate) fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// The block cache of a v1 table (`table::Table::load`): none. Slice
    /// 040: the engine loads only table v2, and its block cache holds v2
    /// pages ([`TableCache::pages`]); v1 tables are test oracles, opened
    /// outside a store.
    pub(crate) fn block_cache(&self) -> Option<SharedCache> {
        None
    }

    /// The store's block cache of table v2 pages, if it has one.
    pub(crate) fn pages(&self) -> Option<&Pages> {
        self.block_cache.as_deref()
    }

    pub(crate) fn stats(&self) -> TableCacheStats {
        TableCacheStats {
            max_open_files: self.max_open,
            open: self.files.load(Ordering::Acquire),
            opened: self.opened.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
            pinned: self.pinned_tables.load(Ordering::Relaxed),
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

    /// A handle for table `meta.number`, not loaded.
    pub(crate) fn handle(self: &Arc<Self>, meta: TableMeta, l0: bool) -> Arc<TableHandle> {
        Arc::new(TableHandle {
            meta,
            l0,
            pin: OnceLock::new(),
            slot: ArcSwapOption::empty(),
            cache: Some(Arc::clone(self)),
            loading: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// A handle for a table just written (a flush's in L0, a compaction's
    /// below), loaded: what `Table2::open` verifies (the footer, filter
    /// and index pages) is verified here, and the table is in the cache
    /// for its first reads.
    pub(crate) fn register(
        self: &Arc<Self>,
        meta: TableMeta,
        l0: bool,
    ) -> Result<Arc<TableHandle>> {
        let h = self.handle(meta, l0);
        h.table()?;
        Ok(h)
    }

    /// Loads `h`'s table, or waits for the thread loading it. On success
    /// the table is in the handle's slot.
    fn load(self: &Arc<Self>, h: &Arc<TableHandle>) -> Result<Arc<LoadedTable>> {
        let mut held = self.lock();
        loop {
            if let Some(t) = h.slot.load_full() {
                return Ok(t);
            }
            if !h.loading.load(Ordering::Relaxed) {
                h.loading.store(true, Ordering::Relaxed);
                break;
            }
            held = self.wait(held);
        }
        drop(held);
        let r = LoadedTable::load(self, &h.meta);
        let mut held = self.lock();
        h.loading.store(false, Ordering::Relaxed);
        let r = r.map(|t| {
            let t = Arc::new(t);
            h.slot.store(Some(Arc::clone(&t)));
            self.opened.fetch_add(1, Ordering::Relaxed);
            // Pinned: L0's, and any that leaves the metadata share roomy
            // (see "Pinned tables" in the module docs). The charge for `t`
            // is already in `live`.
            if self.pins(h, &t) {
                // Set once: a handle loads once while pinned.
                if h.pin.set(Arc::clone(&t)).is_ok() {
                    self.pinned_tables.fetch_add(1, Ordering::Relaxed);
                }
            } else if !h.in_ring.swap(true, Ordering::Relaxed) {
                let Rings {
                    meta, meta_swept, ..
                } = &mut *held.rings;
                push_ring(meta, meta_swept, Arc::downgrade(h));
            }
            t
        });
        drop(held);
        self.cv.notify_all();
        r
    }

    /// The open file of `slot`, opening it if it is closed: within
    /// `max_open_files`, closing an idle file first or waiting for one to
    /// be released if the bound is reached (see the module docs).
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
        let r = self.fs.open(&table_path(&self.dir, slot.number));
        let mut held = self.lock();
        slot.opening.store(false, Ordering::Relaxed);
        let mut token = token;
        let r = match r {
            Ok(file) => {
                // Pinned while fewer than half the places are (see
                // "Pinned files" in the module docs).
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

    /// Drops the least recently used unpinned table's metadata (and so its
    /// file) from its slot, if there is one. Lock held. Pinned tables are
    /// never in the ring. A table a read or compaction holds by `Arc` is
    /// evicted only if `allow_held` (review fix 1): its slot empties, and
    /// its bytes, still live until the last holder drops it, are counted
    /// as pending so `make_room` does not evict more in their place.
    fn evict_meta(&self, held: &mut Held<'_>, allow_held: bool) -> bool {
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
            let Some(t) = h.slot.load_full().filter(|_| h.pin.get().is_none()) else {
                h.in_ring.store(false, Ordering::Relaxed);
                continue;
            };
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
            h.in_ring.store(false, Ordering::Relaxed);
            // Dropped here if nothing else holds it: its charge is
            // released, and its file closed.
            drop(h.slot.swap(None));
            self.evicted.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Evicts tables until `extra` more metadata bytes fit the share, or
    /// nothing more can be evicted. Lock held. Idle tables go first; a held
    /// one only when no idle one is left, and its bytes (pending) count as
    /// freed: they are, when its last holder drops it, with no further
    /// call here (review fix 1). Returns whether `extra` fits; `false`
    /// means nothing more can be evicted (slice 048a: `MetaCharge::set`
    /// charges regardless only then).
    fn make_room(&self, held: &mut Held<'_>, extra: u64) -> bool {
        let limit = self.ledger.limits.metadata;
        while self
            .ledger
            .live()
            .2
            .saturating_sub(self.pending.load(Ordering::SeqCst))
            .saturating_add(extra)
            > limit
        {
            if !self.evict_meta(held, false) && !self.evict_meta(held, true) {
                return false;
            }
        }
        true
    }

    /// Waits until every handle of `handles` is gone: no version and no
    /// read holds the table any more (see "Deleting tables" in the module
    /// docs), or until `stop` holds (slice 030, F9: the store was poisoned
    /// or is shutting down). Returns whether every handle is gone. The
    /// caller holds none of them.
    ///
    /// `stop` is checked under the cache lock, so it must take no engine
    /// lock; whoever makes it true then calls [`TableCache::wake_waiters`],
    /// which takes the cache lock before it notifies, so no wakeup is lost.
    /// Slice 048a: the store's `stop` also holds once a long-lived pin is
    /// live; a new pin wakes the waiters while a compaction waits (see
    /// "Deleting tables" in the module docs).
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
    /// `stop` condition just became true sees it (slice 030, F9).
    pub(crate) fn wake_waiters(&self) {
        self.wake();
    }
}

// ---------------------------------------------------------------------------
// Deferred deletions (slice 048a)

/// One compaction's inputs whose deletion a long-lived reader deferred.
#[derive(Debug)]
struct Deferred {
    numbers: Vec<u64>,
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
    /// Defers one compaction's inputs: `numbers` and their handles.
    pub(crate) fn push(&self, numbers: Vec<u64>, handles: Vec<Weak<TableHandle>>) {
        let mut l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        l.push(Deferred { numbers, handles });
        self.len.store(l.len() as u64, Ordering::Release);
    }

    /// Whether no deletion is deferred.
    pub(crate) fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }

    /// Takes out every entry none of whose handles is alive and returns
    /// their table numbers, in the order they were deferred. With
    /// `ignore_weak` (the `PurgeIgnoresWeak` canary) every entry.
    pub(crate) fn take_unreferenced(&self, ignore_weak: bool) -> Vec<u64> {
        let mut l = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = Vec::new();
        l.retain(|d| {
            let gone = ignore_weak || d.handles.iter().all(|w| w.strong_count() == 0);
            if gone {
                out.extend_from_slice(&d.numbers);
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
    /// `TableCache::evict_meta`); 0 if none.
    pending: AtomicU64,
}

impl Drop for MetaCharge {
    fn drop(&mut self) {
        // The pending count goes first, then the charge (with the field's
        // own drop): `make_room`, which reads `live` and then `pending`,
        // may see the bytes as still live but never as freed twice, so it
        // can evict too much for a moment, never too little.
        let p = self.pending.load(Ordering::Relaxed);
        if p > 0
            && let Some(cache) = &self.room
        {
            cache.pending.fetch_sub(p, Ordering::SeqCst);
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
        }
    }

    /// Counts the charge as pending: its table was evicted while held
    /// (see `TableCache::evict_meta`). Once; lock held.
    pub(crate) fn mark_pending(&self) {
        if self.bytes > 0
            && let Some(cache) = &self.room
            && self
                .pending
                .compare_exchange(0, self.bytes, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            cache.pending.fetch_add(self.bytes, Ordering::SeqCst);
        }
    }

    /// A charge to `cache`'s ledger that makes room in it.
    pub(crate) fn in_cache(cache: &Arc<TableCache>) -> MetaCharge {
        MetaCharge::new(&cache.ledger, Some(cache))
    }

    /// Makes the charge `bytes`. Growth that fits the share's free room
    /// (the test [`TableCache::make_room`] makes: live less pending, plus
    /// the growth, within the limit) is added with one compare-and-swap,
    /// without the cache lock; only growth that needs room made by
    /// eviction takes the lock (slice 048a, review P2: long-lived
    /// iterators on many threads grow their charges at every seek).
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
    /// closed. The hot path (slice 029 fix round): the open file is pinned
    /// by an `ArcSwap` guard for the read, with no shared reference count;
    /// an eviction meanwhile cannot close it (see
    /// [`TableCache::evict_file`]). Waiting openers are woken after.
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
// Loaded tables (slice 040: table v2)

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

/// An open table v2 as the table cache holds it (slice 040): the table,
/// read through its file slot (opened and closed by the cache within
/// `max_open_files`), its CLOCK reference bit and its metadata charge.
#[derive(Debug)]
pub(crate) struct LoadedTable {
    table: Table2,
    /// The table cache's reference bit (slice 029): set on access, cleared
    /// by the CLOCK hand.
    used: AtomicBool,
    /// [`LoadedTable::metadata_bytes`], charged to the store's metadata
    /// share while the table lives (slice 028), so a table a compaction
    /// removed counts until its last reader drops it.
    charge: Option<MetaCharge>,
    /// The reader gap `g` of its point reads (slice 044a), the table
    /// cache's when it loaded.
    gap: Arc<AtomicU8>,
}

impl LoadedTable {
    /// Opens table `meta` through `cache` (slice 040): its file within
    /// `max_open_files` (the slot opens it to learn its length), then
    /// `Table2::open` (the footer, then the filter and index: two reads,
    /// every page verified) under the identity the manifest records (the
    /// file number, the origin store and shard, the table's nonce; slice
    /// 039), with the page count the manifest records. The metadata is
    /// charged once the table is open, making room in the share first.
    pub(crate) fn load(cache: &Arc<TableCache>, meta: &TableMeta) -> Result<LoadedTable> {
        let path = table_path(cache.dir(), meta.number);
        let slot = FileSlot::new(meta.number);
        let len = slot.read(cache, |f| Ok(f.len()))?;
        let file = Arc::new(SlotFile {
            slot,
            cache: Arc::clone(cache),
            len,
        });
        let fs: Arc<dyn Fs> = Arc::new(SlotFs {
            inner: Arc::clone(&cache.fs),
            file,
        });
        let pages = u32::try_from(meta.size.div_ceil(PAGE_SIZE as u64)).map_err(|_| {
            Error::corruption(format!(
                "table {}: {} bytes is more than 2^32 pages",
                meta.number, meta.size
            ))
        })?;
        // Slice 040 review (L3): what the footer implies is charged, making
        // room in the share first, before the second read allocates the
        // filter and index; once open, the charge is set to the exact
        // bytes. A failed open drops the charge.
        let mut charge = MetaCharge::in_cache(cache);
        let table = Table2::open_charged(&fs, &path, pages, identity(meta), &mut |f| {
            charge.set(
                Table2::implied_bytes(f, pages)
                    + (f.smallest.capacity() + f.largest.capacity()) as u64
                    + TABLE_OVERHEAD as u64,
            );
            Ok(())
        })?;
        let mut t = LoadedTable {
            table,
            used: AtomicBool::new(false),
            charge: None,
            gap: cache.read_gap_cell(),
        };
        charge.set(t.metadata_bytes());
        t.charge = Some(charge);
        Ok(t)
    }

    /// `table` around a table opened outside a store (tests): not charged.
    pub(crate) fn fixed(table: Table2) -> LoadedTable {
        LoadedTable {
            table,
            used: AtomicBool::new(false),
            charge: None,
            gap: Arc::new(AtomicU8::new(
                crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
            )),
        }
    }

    /// The open table v2.
    #[inline]
    pub(crate) fn table(&self) -> &Table2 {
        &self.table
    }

    /// The bytes the table holds in memory, charged to the metadata share:
    /// [`Table2::resident_bytes`] (filter and index pages, index level 0,
    /// the fence), the footer's two keys and [`TABLE_OVERHEAD`].
    pub(crate) fn metadata_bytes(&self) -> u64 {
        let f = self.table.footer();
        self.table.resident_bytes()
            + (f.smallest.capacity() + f.largest.capacity()) as u64
            + TABLE_OVERHEAD as u64
    }

    /// Sets the table cache's reference bit, if clear (slice 029).
    #[inline]
    pub(crate) fn touch(&self) {
        if !self.used.load(Ordering::Relaxed) {
            self.used.store(true, Ordering::Relaxed);
        }
    }

    /// Counts the table's metadata charge as pending eviction (slice 029
    /// review fix 1): it was evicted from its slot while held.
    pub(crate) fn mark_pending(&self) {
        if let Some(c) = &self.charge {
            c.mark_pending();
        }
    }

    /// Clears the reference bit; returns whether it was set.
    pub(crate) fn take_used(&self) -> bool {
        self.used.swap(false, Ordering::Relaxed)
    }

    /// The newest version of `key` at `snapshot` in this table (slice
    /// 040): the filter (`hash` is `key_hash(key)`), the fence, then
    /// `Table2::get_value_gap` at the store's reader gap (slice 044a)
    /// through the block cache view `cache` (a miss reads and verifies what
    /// the read needs and caches it; a hit verifies nothing; a large value
    /// is read from the file, bypassing the cache). The value goes to `out`
    /// (cleared first, then reserved to the value's length); its kind and
    /// seq (slice 025: an entry cache fill records it) are returned, `None`
    /// if the table holds no version of `key` visible at `snapshot`.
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
        // The filter's hash is reused by the page search (slice 045).
        Ok(self
            .table
            .get_value_hashed(
                key,
                hash,
                snapshot,
                cache,
                out,
                self.gap.load(Ordering::Relaxed),
            )?
            .map(|f| (f.kind, f.seq)))
    }

    /// P0 (design 04 §3.1, slice 044a): prefetches the filter block `hash`
    /// probes.
    #[inline]
    pub(crate) fn prefetch_filter(&self, hash: u64) {
        self.table.prefetch_filter(hash);
    }
}

/// The identity table `meta` is bound to (slice 039): the file number, the
/// origin store and shard, and the table's nonce.
pub(crate) fn identity(meta: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: meta.store_uuid,
        origin_shard: meta.origin_shard,
        object_id: meta.number,
        nonce: meta.nonce,
    }
}

/// A table file as `Table2` reads it (slice 040): every read goes through
/// the table's [`FileSlot`], so the file is open only within
/// `max_open_files` (slice 029).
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
        // shorter read at a table's end or in the next table of a level
        // (slice 041). The buffer is at most `READAHEAD_PAGES` pages, or
        // one longer group.
        self.slot
            .read(&self.cache, |f| f.read_block(offset, len, spare))
            .map_err(to_io)
    }

    fn len(&self) -> u64 {
        self.len
    }
}

/// The `Fs` a table is opened through (slice 040): `open` returns the
/// table's [`SlotFile`]; everything else is the store's `Fs`. Lives only
/// for `Table2::open`.
#[derive(Debug)]
struct SlotFs {
    inner: Arc<dyn Fs>,
    file: Arc<SlotFile>,
}

impl Fs for SlotFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, _path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::clone(&self.file) as Arc<dyn ReadableFile>)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// Handles

/// A table of a version: what the manifest records, and the slot its
/// contents load into (see the module docs).
pub(crate) struct TableHandle {
    pub meta: TableMeta,
    /// An L0 table: pinned when it loads.
    l0: bool,
    /// The table, pinned: set once, never evicted while the handle lives
    /// (L0's, and tables loaded while the metadata share was roomy). The
    /// hot path reads it with one load.
    pin: OnceLock<Arc<LoadedTable>>,
    /// The table while it is loaded (pinned ones included).
    slot: ArcSwapOption<LoadedTable>,
    /// `None` for a handle made around a table opened outside a store
    /// (tests), which stays loaded.
    cache: Option<Arc<TableCache>>,
    /// A load is in progress (cache lock).
    loading: AtomicBool,
    /// In the cache's metadata ring (cache lock).
    in_ring: AtomicBool,
}

impl fmt::Debug for TableHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableHandle")
            .field("meta", &self.meta)
            .field("l0", &self.l0)
            .field("pinned", &self.pin.get().is_some())
            .field("loaded", &self.slot.load().is_some())
            .finish()
    }
}

impl Drop for TableHandle {
    fn drop(&mut self) {
        // `TableCache::wait_unreferenced` waits for this.
        if let Some(c) = &self.cache {
            if self.pin.get().is_some() {
                c.pinned_tables.fetch_sub(1, Ordering::Relaxed);
            }
            c.wake();
        }
    }
}

impl TableHandle {
    /// A handle around `table`, opened outside any table cache; it is
    /// never evicted. For tests and test hooks.
    pub(crate) fn fixed(meta: TableMeta, table: Arc<LoadedTable>) -> Arc<TableHandle> {
        Arc::new(TableHandle {
            meta,
            l0: false,
            pin: OnceLock::from(Arc::clone(&table)),
            slot: ArcSwapOption::new(Some(table)),
            cache: None,
            loading: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// The table, loaded if it is not: for a read that holds it for a
    /// while (an iterator), or a check.
    pub(crate) fn table(self: &Arc<Self>) -> Result<Arc<LoadedTable>> {
        if let Some(t) = self.pin.get() {
            return Ok(Arc::clone(t));
        }
        if let Some(t) = self.slot.load_full() {
            t.touch();
            return Ok(t);
        }
        match &self.cache {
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
    #[inline(never)]
    fn with_unpinned<R>(self: &Arc<Self>, f: impl FnOnce(&LoadedTable) -> Result<R>) -> Result<R> {
        let g = self.slot.load();
        if let Some(t) = g.as_ref() {
            t.touch();
            return f(t);
        }
        drop(g);
        let t = self.table()?;
        f(&t)
    }

    /// P0 (slice 044a): [`LoadedTable::prefetch_filter`] if the table is
    /// loaded; nothing (no load, no reference bit) if it is not.
    #[inline]
    pub(crate) fn prefetch_filter(&self, hash: u64) {
        if let Some(t) = self.pin.get() {
            t.prefetch_filter(hash);
        } else if let Some(t) = self.slot.load().as_ref() {
            t.prefetch_filter(hash);
        }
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
