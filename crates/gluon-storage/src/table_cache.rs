//! The table cache (slice 029, `the design notes`,
//! MEM-2): bounded open table files and paged table metadata.
//!
//! # Identity and contents
//!
//! A version holds one [`TableHandle`] per table: what the manifest
//! records (number, key range, size, seqs, entries) and a slot for the
//! table's contents, an open [`Table`] (filter, index, handles, fence),
//! loaded on first use through [`Fs`] (footer, filter and index: 2–3
//! reads) and dropped when the cache evicts it. A table has one handle for
//! the life of the store session: versions share it by `Arc`.
//!
//! A loaded table reads its data blocks through the block cache, and only
//! on a block-cache miss through its file, which sits in a slot of its own
//! ([`FileSlot`]): opened on demand, closed when the cache evicts it.
//!
//! # Two bounds
//!
//! - **Descriptors (hard).** At most `max_open_files` table files are open
//!   at any instant: the count [`TableCache::files`] covers every open
//!   table file and every open in progress, and an open first reserves its
//!   place. If the bound is reached, the least recently used idle file is
//!   closed *before* the new one opens; if every open file is in use by a
//!   read, the opener waits until one is released. A file is in use only
//!   while a block read (or a table load) runs through it, never while the
//!   reader waits for anything, so a waiter always gets a place: no read
//!   ever fails or exceeds the bound for want of a descriptor.
//! - **Metadata bytes (soft).** Every loaded table is charged to slice
//!   028's metadata share (`Table::metadata_bytes`), and so is the index
//!   and filter a table builder is writing. Every charge that grows goes
//!   through [`MetaCharge::set`], which first evicts the least recently
//!   used unpinned table until the growth fits the share, under the cache
//!   lock, so `metadata.live` never passes the limit while something could
//!   be evicted. Pinned tables are never evicted: L0's (their metadata is
//!   loaded at flush or open and kept until a compaction removes them),
//!   and tables a read or compaction holds by `Arc`. If those alone pass
//!   the share, `memory_usage().over` says so and nothing fails.
//!
//! Eviction is CLOCK (second chance): an access sets the table's (or the
//! file's) reference bit with a relaxed store, only if clear; the hand
//! clears a set bit and passes, and evicts the first entry whose bit is
//! clear and that nobody holds. L0 files are evictable (their metadata is
//! not).
//!
//! # The hot path
//!
//! A point read pins the super version (one `ArcSwap` load, as before),
//! then per probed table loads the handle's slot (one `ArcSwap` load, no
//! lock, no shared reference count while a per-thread debt slot is free)
//! and sets the reference bit if clear. A block-cache hit never touches
//! the file. Only a table or a file not open takes the cache lock.
//!
//! # Deleting tables
//!
//! A compaction deletes its inputs only after the manifest edit that drops
//! them is synced (unchanged), and, since this slice, only once no reader
//! holds them: it waits for the inputs' handles to drop
//! ([`TableCache::wait_unreferenced`]). A reader of an older version (a
//! long scan, a get that pinned the version before the install) holds the
//! handles through that version, so the files it may still have to reopen
//! stay on disk until it is done; the descriptor bound can close their
//! files meanwhile. A table is closed when its handle and the last read
//! holding it are gone, and only then deleted. Readers never wait for a
//! compaction, so the wait ends.
//!
//! This relies on no public API holding a version across calls: `get`,
//! `multi_get`, `scan` and `scan_at` pin a super version for the call
//! only, and a [`Snapshot`](crate::db::Snapshot) holds a sequence number,
//! not a version. A caller-driven holder would block the compaction's
//! deletion step, and so the next compaction, for as long as it lives.
//!
//! TODO(streaming iterator): a public iterator that lives across calls
//! must hold its version without blocking compaction forever. It should
//! register as a reader that `wait_unreferenced` can skip: for example,
//! compaction leaves such a reader's inputs to a deferred-deletion list
//! (deleted when the iterator drops them, after the manifest edit that
//! dropped them is synced), instead of waiting for it.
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
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};

use arc_swap::ArcSwapOption;

use crate::budget::{self, Charge, Ledger};
use crate::error::{Error, Result};
use crate::fs::{Fs, ReadableFile};
use crate::key::{Kind, Seq};
use crate::manifest::TableMeta;
use crate::table::{SharedCache, Table, table_path};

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
    /// table's footer, index and filter, counted once.
    pub opened: u64,
    /// Tables the cache closed to stay within a bound since the store
    /// opened.
    pub evicted: u64,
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
    /// The store's block cache, which every loaded table reads through.
    block_cache: Option<SharedCache>,
    ledger: Arc<Ledger>,
    max_open: u64,
    /// Table files open, or reserved by an open in progress. Raised only
    /// under the lock, after the check against `max_open`; lowered when a
    /// file closes ([`FileToken`]).
    files: AtomicU64,
    opened: AtomicU64,
    evicted: AtomicU64,
    rings: Mutex<Rings>,
    /// Signalled when a file closes, a load or open ends, or a handle
    /// drops.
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
        block_cache: Option<SharedCache>,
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
            rings: Mutex::new(Rings::default()),
            cv: Condvar::new(),
        })
    }

    pub(crate) fn ledger(&self) -> &Arc<Ledger> {
        &self.ledger
    }

    pub(crate) fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    pub(crate) fn block_cache(&self) -> Option<SharedCache> {
        self.block_cache.clone()
    }

    pub(crate) fn stats(&self) -> TableCacheStats {
        TableCacheStats {
            max_open_files: self.max_open,
            open: self.files.load(Ordering::Acquire),
            opened: self.opened.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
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
            slot: ArcSwapOption::empty(),
            cache: Some(Arc::clone(self)),
            loading: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// A handle for a table just written (a flush's in L0, a compaction's
    /// below), loaded: what `Table::open` verified before slice 029 is
    /// verified here, and the table is in the cache for its first reads.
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
    fn load(self: &Arc<Self>, h: &Arc<TableHandle>) -> Result<Arc<Table>> {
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
        let r = Table::load(self, h.meta.number);
        let mut held = self.lock();
        h.loading.store(false, Ordering::Relaxed);
        let r = r.map(|t| {
            let t = Arc::new(t);
            h.slot.store(Some(Arc::clone(&t)));
            self.opened.fetch_add(1, Ordering::Relaxed);
            if !h.l0 && !h.in_ring.swap(true, Ordering::Relaxed) {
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
                };
            }
            if !self.evict_file(&mut held) {
                held = self.wait(held);
            }
        };
        drop(held);
        let r = self.fs.open(&table_path(&self.dir, slot.number));
        let mut held = self.lock();
        slot.opening.store(false, Ordering::Relaxed);
        let r = match r {
            Ok(file) => {
                let f = Arc::new(OpenFile {
                    file,
                    used: AtomicBool::new(false),
                    _token: token,
                });
                slot.file.store(Some(Arc::clone(&f)));
                if !slot.in_ring.swap(true, Ordering::Relaxed) {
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

    /// Closes the least recently used idle table file, if there is one.
    /// Lock held. A file is idle if no read holds it: the slot's is its
    /// only reference.
    fn evict_file(&self, held: &mut Held<'_>) -> bool {
        let n = held.rings.files.len();
        for _ in 0..2 * n + 1 {
            let Some(w) = held.rings.files.pop_front() else {
                return false;
            };
            let Some(slot) = w.upgrade() else {
                continue;
            };
            let Some(f) = slot.file.load_full() else {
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
    /// file), if there is one. Lock held. Pinned: an L0 table (never in
    /// the ring) or one a read or compaction holds by `Arc`.
    fn evict_meta(&self, held: &mut Held<'_>) -> bool {
        let n = held.rings.meta.len();
        for _ in 0..2 * n + 1 {
            let Some(w) = held.rings.meta.pop_front() else {
                return false;
            };
            let Some(h) = w.upgrade() else {
                continue;
            };
            let Some(t) = h.slot.load_full() else {
                h.in_ring.store(false, Ordering::Relaxed);
                continue;
            };
            // `t` and the slot: 2. A third is a holder.
            if t.take_used() || Arc::strong_count(&t) > 2 {
                held.rings.meta.push_back(w);
                continue;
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
    /// nothing more can be evicted. Lock held.
    fn make_room(&self, held: &mut Held<'_>, extra: u64) {
        let limit = self.ledger.limits.metadata;
        while self.ledger.live().2.saturating_add(extra) > limit {
            if !self.evict_meta(held) {
                return;
            }
        }
    }

    /// Waits until every handle of `handles` is gone: no version and no
    /// read holds the table any more (see "Deleting tables" in the module
    /// docs). The caller holds none of them. Ends only because no public
    /// API holds a version across calls.
    // TODO(streaming iterator): skip readers registered as long-lived and
    // defer their inputs' deletion instead of waiting (module docs).
    pub(crate) fn wait_unreferenced(&self, handles: &[Weak<TableHandle>]) {
        let mut held = self.lock();
        while handles.iter().any(|w| w.strong_count() > 0) {
            held = self.wait(held);
        }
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
}

impl MetaCharge {
    pub(crate) fn new(ledger: &Arc<Ledger>, room: Option<&Arc<TableCache>>) -> MetaCharge {
        MetaCharge {
            charge: Charge::new(ledger, budget::Kind::Metadata, 0),
            bytes: 0,
            room: room.cloned(),
        }
    }

    /// A charge to `cache`'s ledger that makes room in it.
    pub(crate) fn in_cache(cache: &Arc<TableCache>) -> MetaCharge {
        MetaCharge::new(&cache.ledger, Some(cache))
    }

    /// Makes the charge `bytes`.
    pub(crate) fn set(&mut self, bytes: u64) {
        match &self.room {
            Some(cache) if bytes > self.bytes => {
                let mut held = cache.lock();
                cache.make_room(&mut held, bytes - self.bytes);
                self.charge.set(bytes);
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
            file: ArcSwapOption::empty(),
            opening: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// The open file, opening it through `cache` if it is closed. A read
    /// holds the returned `Arc` only while it reads.
    pub(crate) fn get(self: &Arc<Self>, cache: &Arc<TableCache>) -> Result<Arc<OpenFile>> {
        if let Some(f) = self.file.load_full() {
            f.touch();
            return Ok(f);
        }
        cache.open_file(self)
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
}

impl Drop for FileToken {
    fn drop(&mut self) {
        self.cache.files.fetch_sub(1, Ordering::AcqRel);
        self.cache.wake();
    }
}

// ---------------------------------------------------------------------------
// Handles

/// A table of a version: what the manifest records, and the slot its
/// contents load into (see the module docs).
pub(crate) struct TableHandle {
    pub meta: TableMeta,
    /// An L0 table: its metadata stays loaded while the handle lives.
    l0: bool,
    slot: ArcSwapOption<Table>,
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
            .field("loaded", &self.slot.load().is_some())
            .finish()
    }
}

impl Drop for TableHandle {
    fn drop(&mut self) {
        // `TableCache::wait_unreferenced` waits for this.
        if let Some(c) = &self.cache {
            c.wake();
        }
    }
}

impl TableHandle {
    /// A handle around `table`, opened outside any table cache; it is
    /// never evicted. For tests and test hooks.
    pub(crate) fn fixed(meta: TableMeta, table: Arc<Table>) -> Arc<TableHandle> {
        Arc::new(TableHandle {
            meta,
            l0: false,
            slot: ArcSwapOption::new(Some(table)),
            cache: None,
            loading: AtomicBool::new(false),
            in_ring: AtomicBool::new(false),
        })
    }

    /// The table, loaded if it is not: for a read that holds it for a
    /// while (an iterator), or a check.
    pub(crate) fn table(self: &Arc<Self>) -> Result<Arc<Table>> {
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

    /// Runs `f` on the table, loaded if it is not. The hot path: a loaded
    /// table is pinned by an `ArcSwap` guard, with no lock and no shared
    /// count while a per-thread slot is free.
    #[inline]
    pub(crate) fn with<R>(self: &Arc<Self>, f: impl FnOnce(&Table) -> Result<R>) -> Result<R> {
        let g = self.slot.load();
        if let Some(t) = g.as_ref() {
            t.touch();
            return f(t);
        }
        drop(g);
        let t = self.table()?;
        f(&t)
    }

    /// `Table::get_hashed` through [`TableHandle::with`].
    #[inline]
    pub(crate) fn get_hashed(
        self: &Arc<Self>,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
    ) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        self.with(|t| t.get_hashed(key, hash, snapshot))
    }
}
