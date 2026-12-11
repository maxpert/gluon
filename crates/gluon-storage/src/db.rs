//! The engine: open, write, read, flush and compact one store
//! (`the design notes` §P5, slice 005).
//!
//! # Store layout
//!
//! ```text
//! <dir>/CURRENT             names the manifest (manifest.rs)
//! <dir>/MANIFEST-{n:016x}   the manifest (manifest.rs)
//! <dir>/{n:016x}.gtb        tables (table.rs)
//! <dir>/wal/{n:016x}.log    WAL segments (wal.rs)
//! ```
//!
//! Every number comes from one `next_file` counter.
//!
//! # Concurrency
//!
//! Writes, flushes and compactions run inline under one writer mutex, so
//! seqs are assigned and published in order. Readers take no lock (fix F2,
//! `the design notes`): they load the current
//! [`SuperVersion`] (memtable, sealed memtables, version) from an
//! [`ArcSwap`], then the visible seq from an atomic, and read through the
//! pinned `Arc`s. A table a compaction removed stays readable through its
//! handle until the last reader drops it. Only `snapshot()` and a
//! snapshot's drop take a lock: the snapshot list's. The ordering
//! arguments are on `Db::pin`, `Db::install`, `Db::write` and
//! [`Db::snapshot`].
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
//! - Flush: roll the WAL to segment R (syncing the old one), seal the
//!   memtable, build and sync the table, sync the directory, append and sync
//!   the manifest edit, and only then delete the WAL segments below R.
//! - Compaction: outputs synced, directory synced, one manifest edit that
//!   adds the outputs and removes the inputs synced, and only then the
//!   inputs deleted.
//! - Open: see [`Db::open`].
//!
//! Any I/O error on the write, flush or compaction path poisons the store:
//! every later write, flush, compaction or `sync_wal` returns
//! [`Error::Poisoned`]. Reads keep working.

use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use arc_swap::{ArcSwap, Guard};

use crate::batch::{BatchIter, BatchOp, WriteBatch};
use crate::cache::BlockCache;
use crate::compaction::{self, Job, MAX_LEVELS, Pick};
use crate::error::{Error, Result};
use crate::fs::Fs;
use crate::iter::{self, Source};
use crate::key::{Kind, MAX_SEQ, Seq, key_hash};
use crate::manifest::{self, ManifestWriter, TableMeta, VersionEdit, VersionState};
use crate::memtable::Memtable;
use crate::table::{self, BlockHandle, SharedCache, Table, TableBuilder, TableOptions, table_path};
use crate::wal::{self, WalWriter};

const CURRENT: &str = "CURRENT";
const CURRENT_TMP: &str = "CURRENT.tmp";
const WAL_DIR: &str = "wal";

/// Bound on the compactions one call runs back to back. Triggered
/// compaction ends on its own (levels are bounded and each step moves data
/// down); this only guards against a hang if that reasoning were wrong.
const MAX_COMPACTIONS_PER_CALL: usize = 1024;

/// Engine options (m0-plan §P5).
#[derive(Debug, Clone)]
pub struct Options {
    /// Flush the memtable once its approximate size reaches this.
    pub memtable_bytes: usize,
    /// Target size of a WAL segment.
    pub wal_segment_bytes: u64,
    /// Target size of a table data block.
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
    /// accepts; a larger batch is `InvalidArgument`. At most 256 MiB, which
    /// is also the default: one batch must not push a flushed table's index
    /// block past its `u32` length.
    pub max_batch_bytes: usize,
    /// Capacity of the block cache shared by every table, in bytes
    /// (slice 012). Default 8 MiB; 0 disables the cache.
    pub block_cache_bytes: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            memtable_bytes: 64 << 20,
            wal_segment_bytes: 64 << 20,
            block_bytes: 4096,
            table_bytes: 64 << 20,
            l0_compaction_trigger: 4,
            level_base_bytes: 256 << 20,
            level_multiplier: 10,
            sync_writes: false,
            max_batch_bytes: MAX_BATCH_BYTES,
            block_cache_bytes: 8 << 20,
        }
    }
}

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
    ///
    /// `wal_segment_bytes` has no limit: the WAL rolls before a write once
    /// the segment is at least that long, so any value works (0 rolls
    /// before every write). The size comparisons and the level targets
    /// saturate, so no value overflows.
    fn check(&self) -> Result<()> {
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
        if self.l0_compaction_trigger == 0 {
            return bad("l0_compaction_trigger must be at least 1".into());
        }
        if self.level_base_bytes == 0 {
            return bad("level_base_bytes must be at least 1".into());
        }
        if self.level_multiplier == 0 {
            return bad("level_multiplier must be at least 1".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Versions

/// An open table and what the manifest records about it.
#[derive(Debug)]
pub(crate) struct TableHandle {
    pub meta: TableMeta,
    pub table: Arc<Table>,
}

/// The tables of the store, per level: L0 newest first, L1+ sorted by key
/// and non-overlapping.
#[derive(Debug, Clone, Default)]
pub(crate) struct Version {
    pub levels: Vec<Vec<Arc<TableHandle>>>,
}

impl Version {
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

    fn oldest(&self) -> Option<Seq> {
        lock(&self.live).keys().next().copied()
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

impl Drop for Snapshot {
    fn drop(&mut self) {
        self.list.release(self.seq);
    }
}

/// State only the writer touches, under the writer mutex.
#[derive(Debug)]
struct Writer {
    wal: WalWriter,
    manifest: ManifestWriter,
    next_file: u64,
    /// The last seq assigned (and published).
    last_seq: Seq,
    /// Live WAL segments, ascending: the recovered chain, then every
    /// segment this session created.
    wal_segments: Vec<u64>,
    /// Per level, the largest key of the last table compacted out of it.
    compact_pointers: Vec<Vec<u8>>,
    poisoned: bool,
}

impl Writer {
    fn check(&self) -> Result<()> {
        if self.poisoned {
            Err(Error::Poisoned)
        } else {
            Ok(())
        }
    }

    /// Poisons the store on any error. Callers check their arguments
    /// before the first fallible step, so an error here comes from I/O or
    /// from state that may now be half changed (a rolled WAL, a sealed
    /// memtable), and nothing may build on it.
    fn guard<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.poisoned = true;
        }
        r
    }
}

/// Takes the next number from the store's file-number counter.
pub(crate) fn alloc_number(next_file: &mut u64) -> Result<u64> {
    let n = *next_file;
    *next_file = n
        .checked_add(1)
        .ok_or_else(|| Error::corruption("file number counter overflow"))?;
    Ok(n)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An open store. `Send + Sync`.
pub struct Db {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    opts: Options,
    table_opts: TableOptions,
    writer: Mutex<Writer>,
    /// The current super version. Stored only under the writer mutex
    /// (`Db::install`); loaded by readers with no lock.
    current: ArcSwap<SuperVersion>,
    /// The newest seq readers may see. Stored (`Release`) only under the
    /// writer mutex, after the memtable inserts of every seq up to it;
    /// loaded with `Acquire`.
    visible: AtomicU64,
    snapshots: Arc<Snapshots>,
    /// The block cache every table shares (slice 012); `None` when
    /// `block_cache_bytes` is 0.
    cache: Option<SharedCache>,
}

impl fmt::Debug for Db {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Db")
            .field("dir", &self.dir)
            .field("opts", &self.opts)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// File names

/// Exactly 16 lowercase hex digits.
fn parse_hex16(s: &str) -> Option<u64> {
    if s.len() != 16 || !s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    u64::from_str_radix(s, 16).ok()
}

fn parse_suffixed(name: &str, suffix: &str) -> Option<u64> {
    parse_hex16(name.strip_suffix(suffix)?)
}

fn parse_table_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".gtb")
}

fn parse_manifest_name(name: &str) -> Option<u64> {
    parse_hex16(name.strip_prefix("MANIFEST-")?)
}

fn parse_log_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".log")
}

fn parse_seal_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".seal")
}

/// The number in any store file name (`*.gtb`, `MANIFEST-*` in the store
/// directory; `*.log`, `*.seal` in `wal/`).
fn top_number(name: &str) -> Option<u64> {
    parse_table_name(name).or_else(|| parse_manifest_name(name))
}

fn wal_number(name: &str) -> Option<u64> {
    parse_log_name(name).or_else(|| parse_seal_name(name))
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

/// The manifest's record of a table the builder just finished.
fn manifest_meta(m: table::TableMeta) -> TableMeta {
    TableMeta {
        number: m.number,
        size: m.size,
        smallest: m.smallest,
        largest: m.largest,
        min_seq: m.min_seq,
        max_seq: m.max_seq,
        entries: m.entries,
    }
}

/// Checks the shape of a recovered version: key ranges are ordered within
/// each table, and L1+ tables are sorted and do not overlap.
fn check_version(levels: &[Vec<TableMeta>]) -> Result<()> {
    for (l, tables) in levels.iter().enumerate() {
        for t in tables {
            if t.smallest > t.largest {
                return Err(Error::corruption(format!(
                    "table {} at L{l}: smallest key above largest",
                    t.number
                )));
            }
        }
        if l == 0 {
            continue;
        }
        for w in tables.windows(2) {
            if w[0].largest >= w[1].smallest {
                return Err(Error::corruption(format!(
                    "tables {} and {} overlap at L{l}",
                    w[0].number, w[1].number
                )));
            }
        }
    }
    Ok(())
}

impl Db {
    /// Opens (or creates) the store in `dir`.
    ///
    /// 1. Creates `dir` and `dir/wal`, and syncs `dir`'s parent, `dir` and
    ///    `dir/wal`.
    /// 2. Recovers the manifest. With no `CURRENT`, a directory holding a
    ///    table is `Corruption` (nothing is deleted); otherwise the store is
    ///    new: the leftovers of a first open that never completed
    ///    (`MANIFEST-*`, `CURRENT.tmp`, `wal/*.log`, `wal/*.seal`) are
    ///    deleted and the directories synced.
    /// 3. Opens every table of the version, verifying its footer.
    /// 4. Recovers the WAL from the manifest's `log_number` and replays it
    ///    into a new memtable at the records' seqs.
    /// 5. `last_seq = max(manifest last_seq, WAL max seq)`.
    /// 6. Seals the WAL tail as recovery read it.
    /// 7. Creates WAL segment N continuing the tail.
    /// 8. Installs manifest M with a snapshot of the version, the recovered
    ///    `log_number` and `next_file` above every number in use or present.
    /// 9. Deletes unreferenced tables, WAL segments off the chain, stray
    ///    seals, old manifests and `CURRENT.tmp`, then syncs the
    ///    directories.
    ///
    /// Any failure before step 9 deletes nothing of the old store.
    pub fn open(fs: Arc<dyn Fs>, dir: &Path, opts: Options) -> Result<Db> {
        opts.check()?;
        let dir = dir.to_path_buf();
        let wal_dir = dir.join(WAL_DIR);

        // 1. The directories, durably (slice 001 decision 13b).
        fs.create_dir_all(&dir)?;
        fs.create_dir_all(&wal_dir)?;
        fs.sync_dir(&parent_dir(&dir))?;
        fs.sync_dir(&dir)?;
        fs.sync_dir(&wal_dir)?;

        let top = fs.list(&dir)?;
        let wal_names = fs.list(&wal_dir)?;
        // The largest number of any store file present.
        let present_max = top
            .iter()
            .filter_map(|n| top_number(n))
            .chain(wal_names.iter().filter_map(|n| wal_number(n)))
            .max();

        // 2. The manifest, or a new store (reading 7).
        let state = if top.iter().any(|n| n == CURRENT) {
            manifest::recover(&fs, &dir)?
        } else {
            if let Some(t) = top.iter().find(|n| parse_table_name(n).is_some()) {
                return Err(Error::corruption(format!(
                    "{}: no CURRENT, but table {t} exists",
                    dir.display()
                )));
            }
            // A first open that never completed acknowledged nothing.
            let mut removed_top = false;
            for name in &top {
                if parse_manifest_name(name).is_some() || name == CURRENT_TMP {
                    fs.remove(&dir.join(name))?;
                    removed_top = true;
                }
            }
            let mut removed_wal = false;
            for name in &wal_names {
                if wal_number(name).is_some() {
                    fs.remove(&wal_dir.join(name))?;
                    removed_wal = true;
                }
            }
            if removed_top {
                fs.sync_dir(&dir)?;
            }
            if removed_wal {
                fs.sync_dir(&wal_dir)?;
            }
            VersionState::default()
        };
        check_version(&state.levels)?;

        // 3. Every table of the version, sharing one block cache. Opening
        //    reads no data block, so the cache starts empty.
        let cache: Option<SharedCache> =
            (opts.block_cache_bytes > 0).then(|| Arc::new(BlockCache::new(opts.block_cache_bytes)));
        let mut version = Version::default();
        for (l, metas) in state.levels.iter().enumerate() {
            if l >= MAX_LEVELS && !metas.is_empty() {
                return Err(Error::corruption(format!(
                    "table at L{l}, below the deepest level L{}",
                    MAX_LEVELS - 1
                )));
            }
            let mut level = Vec::with_capacity(metas.len());
            for m in metas {
                let path = table_path(&dir, m.number);
                let table = Table::open_cached(&fs, &path, m.number, cache.clone())
                    .map_err(|e| missing_is_corruption(e, &path))?;
                level.push(Arc::new(TableHandle {
                    meta: m.clone(),
                    table,
                }));
            }
            version.levels.push(level);
        }

        // 4. The WAL from the floor, replayed.
        let floor = state.log_number;
        let rec = wal::recover(&fs, &dir, floor)?;
        if rec.tail.is_none() && floor > 0 {
            return Err(Error::corruption(format!(
                "WAL floor segment {floor} is missing"
            )));
        }
        let mem = Memtable::new();
        for (seq, body) in &rec.records {
            for (i, op) in BatchIter::new(body)?.enumerate() {
                let op = op?;
                mem.insert(op.key, seq + i as u64, op.kind, op.value);
            }
        }

        // 5. The seq counter. A WAL tail continues from the manifest's
        //    last_seq at least (a flush records LastSeq(s) only after the
        //    segment starting at s + 1 exists), so the new segment below
        //    can continue it.
        if rec.tail.is_some() && rec.max_seq < state.last_seq {
            return Err(Error::corruption(format!(
                "WAL ends at seq {}, below the manifest's last seq {}",
                rec.max_seq, state.last_seq
            )));
        }
        let last_seq = state.last_seq.max(rec.max_seq);
        if let Some(t) = state.levels.iter().flatten().find(|t| t.max_seq > last_seq) {
            return Err(Error::corruption(format!(
                "table {} holds seq {}, above the last seq {last_seq}",
                t.number, t.max_seq
            )));
        }

        // next_file: above every number recorded, referenced or present
        // (slice 004 ruling on decision 5).
        let referenced = state
            .levels
            .iter()
            .flatten()
            .map(|t| t.number)
            .chain(rec.chain.iter().copied())
            .chain(rec.garbage.iter().copied())
            .chain(present_max)
            .max();
        let mut next_file = state.next_file.max(1);
        if let Some(n) = referenced {
            let above = n
                .checked_add(1)
                .ok_or_else(|| Error::corruption("file number counter overflow"))?;
            next_file = next_file.max(above);
        }

        // 6. Seal the tail exactly as recovery read it (decision 16).
        let (prev, prev_end) = match rec.tail {
            Some(tail) => (tail.0, wal::seal_recovered(&fs, &dir, tail)?),
            None => (0, 0),
        };

        // 7. A new segment continuing the tail.
        let n = alloc_number(&mut next_file)?;
        let wal = WalWriter::create(&fs, &dir, n, prev, prev_end, last_seq + 1)?;

        // 8. A new manifest. The replayed data is still only in the WAL, so
        //    log_number stays the recovered floor.
        let m = alloc_number(&mut next_file)?;
        let snapshot = VersionState {
            levels: version.metas(),
            log_number: floor,
            next_file,
            last_seq,
        };
        let manifest = ManifestWriter::create(&fs, &dir, m, &snapshot)?;

        // 9. Garbage, now that the new manifest is installed.
        let mut wal_segments = rec.chain.clone();
        wal_segments.push(n);
        let live_tables: Vec<u64> = version
            .levels
            .iter()
            .flatten()
            .map(|t| t.meta.number)
            .collect();
        let mut removed_top = false;
        for name in fs.list(&dir)? {
            let dead = if let Some(t) = parse_table_name(&name) {
                t < next_file && !live_tables.contains(&t)
            } else if let Some(x) = parse_manifest_name(&name) {
                x != m
            } else {
                name == CURRENT_TMP
            };
            if dead {
                fs.remove(&dir.join(&name))?;
                removed_top = true;
            }
        }
        let mut removed_wal = false;
        for name in fs.list(&wal_dir)? {
            let dead = if let Some(s) = parse_log_name(&name) {
                s < next_file && !wal_segments.contains(&s)
            } else {
                parse_seal_name(&name).is_some()
            };
            if dead {
                fs.remove(&wal_dir.join(&name))?;
                removed_wal = true;
            }
        }
        if removed_top {
            fs.sync_dir(&dir)?;
        }
        if removed_wal {
            fs.sync_dir(&wal_dir)?;
        }

        let table_opts = TableOptions {
            block_bytes: opts.block_bytes,
            ..TableOptions::default()
        };
        let sv = SuperVersion {
            mem: Arc::new(mem),
            imms: Vec::new(),
            version: Arc::new(version),
        };
        Ok(Db {
            fs,
            dir,
            opts,
            table_opts,
            writer: Mutex::new(Writer {
                wal,
                manifest,
                next_file,
                last_seq,
                wal_segments,
                compact_pointers: Vec::new(),
                poisoned: false,
            }),
            current: ArcSwap::from_pointee(sv),
            visible: AtomicU64::new(last_seq),
            snapshots: Arc::new(Snapshots::default()),
            cache,
        })
    }

    // -----------------------------------------------------------------------
    // Writes

    /// The writer state. A panic while it was held may have left it half
    /// updated, so the store is poisoned then.
    fn writer(&self) -> MutexGuard<'_, Writer> {
        self.writer.lock().unwrap_or_else(|e| {
            let mut w = e.into_inner();
            w.poisoned = true;
            w
        })
    }

    /// The current super version and the visible seq, for one read. Takes
    /// no lock. The guard must not outlive the read.
    ///
    /// Order: the version first, then the seq (ruling 1; RocksDB's order in
    /// `GetImpl`). Why a read pinned so is linearizable:
    ///
    /// - **It sees every write acknowledged before it began.** Such a write
    ///   inserted into the memtable of a version that was `store`d before
    ///   the inserts (`Db::install`), then stored `visible` with `Release`,
    ///   all before the acknowledgement. The `load` here comes after the
    ///   acknowledgement, so by coherence it returns that version or a later
    ///   one; every later one holds the write too, in its memtable, a sealed
    ///   memtable or a table (each install moves data in one step and never
    ///   drops it). The `Acquire` load of `visible` comes after too, so it
    ///   returns that write's seq or a larger one, and synchronises with the
    ///   `Release` store, so the memtable inserts are visible to the read.
    /// - **What it sees is a consistent prefix.** If a memtable switch falls
    ///   between the two loads, the seq may run ahead of the pinned version.
    ///   The read then sees exactly the pinned version's writes: every write
    ///   in a later memtable has a larger seq than every write in the pinned
    ///   ones, so this is the store as of a commit point while the pinned
    ///   version was current. A write still in flight in the pinned memtable
    ///   has a seq above `visible` and is filtered out.
    /// - **Compaction kept what it needs.** A compaction computes
    ///   `oldest <= last_seq` with `visible == last_seq`, and installs its
    ///   version after that. The version load acquires that install, so
    ///   the seq loaded next is at least `last_seq >= oldest`. Compaction
    ///   keeps, per key, every version above `oldest` and the newest at or
    ///   below it, so the newest version at or below the read's seq is in
    ///   the pinned tables, which are immutable.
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
        (sv, self.visible.load(Ordering::Acquire))
    }

    /// The current super version, for the writer path. With the writer
    /// mutex held it is the last one installed.
    fn current(&self) -> Arc<SuperVersion> {
        self.current.load_full()
    }

    /// Replaces the current super version. Writer mutex held: installs and
    /// writes are serialised, so `f` sees the last version installed and
    /// nothing else replaces it meanwhile.
    ///
    /// The new version is published (`store`, which releases) before this
    /// returns, so before any write goes into its new memtable (ruling 2):
    /// a write never lands in a memtable that readers cannot reach.
    fn install(&self, f: impl FnOnce(&SuperVersion) -> SuperVersion) {
        let next = f(&self.current());
        self.current.store(Arc::new(next));
    }

    /// Commits `batch` atomically and returns the seq of its last op. `Ok`
    /// means durable iff `sync`.
    ///
    /// An empty batch, a batch over `Options::max_batch_bytes`, a key or
    /// value over its limit, or a seq above `MAX_SEQ` is `InvalidArgument`
    /// and changes nothing.
    pub fn write(&self, batch: &WriteBatch, sync: bool) -> Result<Seq> {
        if batch.encoded_len() > self.opts.max_batch_bytes {
            return Err(Error::InvalidArgument(format!(
                "batch of {} bytes above max_batch_bytes {}",
                batch.encoded_len(),
                self.opts.max_batch_bytes
            )));
        }
        batch.validate()?;
        if batch.is_empty() {
            return Err(Error::InvalidArgument("empty write batch".into()));
        }
        let ops: Vec<BatchOp<'_>> = BatchIter::new(batch.body())?.collect::<Result<_>>()?;

        let mut w = self.writer();
        w.check()?;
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

        // Make room first: a full memtable is flushed before the write, so
        // a failed flush leaves the write unapplied.
        if self.current().mem.approximate_bytes() >= self.opts.memtable_bytes {
            self.flush_locked(&mut w)?;
            self.compact_triggered(&mut w)?;
        }
        if w.wal.len() >= self.opts.wal_segment_bytes {
            let r = alloc_number(&mut w.next_file);
            let r = w.guard(r)?;
            let rolled = w.wal.rollover(r, first);
            w.guard(rolled)?;
            w.wal_segments.push(r);
        }
        let appended = w.wal.append(first, batch.body());
        w.guard(appended)?;
        if sync {
            let synced = w.wal.sync();
            w.guard(synced)?;
        }

        // Publish (ruling 1, see `Db::pin`): (1) take the memtable from the
        // current version, which under the writer mutex is the last one
        // installed, so already reachable by readers; (2) insert; (3) store
        // `visible` with `Release`, so a reader whose `Acquire` load returns
        // `last` also sees these inserts. A reader that loads an older
        // `visible` filters these seqs out, so the batch appears all at
        // once. Nothing installs a version between (1) and (3): installs
        // take the writer mutex too.
        let mem = Arc::clone(&self.current().mem);
        for (i, op) in ops.iter().enumerate() {
            mem.insert(op.key, first + i as u64, op.kind, op.value);
        }
        w.last_seq = last;
        self.visible.store(last, Ordering::Release);
        Ok(last)
    }

    /// Sets `key` to `value`, syncing iff `Options::sync_writes`.
    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<Seq> {
        let mut b = WriteBatch::new();
        b.put(key, value);
        self.write(&b, self.opts.sync_writes)
    }

    /// Deletes `key`, syncing iff `Options::sync_writes`.
    pub fn delete(&self, key: &[u8]) -> Result<Seq> {
        let mut b = WriteBatch::new();
        b.delete(key);
        self.write(&b, self.opts.sync_writes)
    }

    /// Makes every write so far durable.
    pub fn sync_wal(&self) -> Result<()> {
        let mut w = self.writer();
        w.check()?;
        let r = w.wal.sync();
        w.guard(r)
    }

    // -----------------------------------------------------------------------
    // Flush

    /// Flushes the memtable to an L0 table, then runs the compactions the
    /// triggers ask for. On `Ok` every write so far is durable.
    pub fn flush(&self) -> Result<()> {
        let mut w = self.writer();
        w.check()?;
        self.flush_locked(&mut w)?;
        self.compact_triggered(&mut w)
    }

    /// The flush protocol. Writer mutex held. Does nothing if the memtable
    /// is empty: every write is then in a synced table already.
    fn flush_locked(&self, w: &mut Writer) -> Result<()> {
        let sv = self.current();
        if sv.mem.is_empty() {
            return Ok(());
        }
        // 1. Roll the WAL to R; this syncs the old segment.
        let r = alloc_number(&mut w.next_file);
        let r = w.guard(r)?;
        let first = w.last_seq + 1;
        let rolled = w.wal.rollover(r, first);
        w.guard(rolled)?;
        w.wal_segments.push(r);

        // 2. Seal the memtable; reads see it until the edit is installed.
        let imm = Arc::clone(&sv.mem);
        self.install(|cur| SuperVersion {
            mem: Arc::new(Memtable::new()),
            imms: std::iter::once(Arc::clone(&imm))
                .chain(cur.imms.iter().cloned())
                .collect(),
            version: Arc::clone(&cur.version),
        });

        // 3. The table, synced, and its directory entry synced.
        let built = self.build_l0(w, &imm);
        let handle = w.guard(built)?;

        // 4. The manifest edit, synced.
        let mut edit = VersionEdit::new();
        edit.add_table(0, handle.meta.clone())
            .log_number(r)
            .last_seq(w.last_seq)
            .next_file(w.next_file);
        let appended = w.manifest.append(&edit);
        w.guard(appended)?;
        self.install(|cur| {
            let mut version = (*cur.version).clone();
            if version.levels.is_empty() {
                version.levels.push(Vec::new());
            }
            version.levels[0].insert(0, Arc::clone(&handle));
            SuperVersion {
                mem: Arc::clone(&cur.mem),
                imms: cur
                    .imms
                    .iter()
                    .filter(|m| !Arc::ptr_eq(m, &imm))
                    .cloned()
                    .collect(),
                version: Arc::new(version),
            }
        });

        // 5. The WAL segments below R are no longer needed.
        let old: Vec<u64> = w.wal_segments.iter().copied().filter(|&s| s < r).collect();
        if !old.is_empty() {
            let wal_dir = self.dir.join(WAL_DIR);
            for s in &old {
                let removed = self.fs.remove(&wal::segment_path(&self.dir, *s));
                w.guard(removed.map_err(Error::from))?;
            }
            w.wal_segments.retain(|&s| s >= r);
            let synced = self.fs.sync_dir(&wal_dir);
            w.guard(synced.map_err(Error::from))?;
        }
        Ok(())
    }

    /// Writes `imm` as a new table, syncs it and the directory, and opens
    /// it.
    fn build_l0(&self, w: &mut Writer, imm: &Memtable) -> Result<Arc<TableHandle>> {
        let n = alloc_number(&mut w.next_file)?;
        let path = table_path(&self.dir, n);
        let mut b = TableBuilder::new(&self.fs, &path, n, self.table_opts)?;
        for (key, seq, kind, value) in imm.iter() {
            b.add(&key, seq, kind, &value)?;
        }
        let meta = manifest_meta(b.finish()?);
        self.fs.sync_dir(&self.dir)?;
        let table = Table::open_cached(&self.fs, &path, n, self.cache.clone())?;
        Ok(Arc::new(TableHandle { meta, table }))
    }

    // -----------------------------------------------------------------------
    // Compaction

    /// Runs compaction now: L0 into L1 if L0 holds a table, then whatever
    /// the triggers ask for.
    pub fn compact(&self) -> Result<()> {
        let mut w = self.writer();
        w.check()?;
        let version = Arc::clone(&self.current().version);
        if let Some(pick) = compaction::pick_l0(&version) {
            self.compact_once(&mut w, &pick)?;
        }
        self.compact_triggered(&mut w)
    }

    /// Runs the compactions the triggers ask for, until none does.
    fn compact_triggered(&self, w: &mut Writer) -> Result<()> {
        for _ in 0..MAX_COMPACTIONS_PER_CALL {
            let version = Arc::clone(&self.current().version);
            let Some(pick) = compaction::pick_triggered(
                &version,
                self.opts.l0_compaction_trigger,
                self.opts.level_base_bytes,
                self.opts.level_multiplier,
                &w.compact_pointers,
            ) else {
                return Ok(());
            };
            self.compact_once(w, &pick)?;
        }
        Ok(())
    }

    /// One compaction: merge, commit with one synced edit, install, and
    /// then delete the inputs. Writer mutex held.
    fn compact_once(&self, w: &mut Writer, pick: &Pick) -> Result<()> {
        let r = self.compact_commit(w, pick);
        w.guard(r)
    }

    fn compact_commit(&self, w: &mut Writer, pick: &Pick) -> Result<()> {
        let out_level = pick.output_level();
        let out_level_u8 = u8::try_from(out_level)
            .ok()
            .filter(|&l| usize::from(l) < MAX_LEVELS)
            .ok_or_else(|| Error::corruption(format!("compaction into L{out_level}")))?;
        let level_u8 = out_level_u8 - 1;
        let version = Arc::clone(&self.current().version);
        // The writer mutex is held, so no write publishes meanwhile and
        // `visible == last_seq`. `oldest()` reads the list under its lock; a
        // snapshot that registers after that reads `visible` under the same
        // lock, so it gets `last_seq`, which is at least `oldest` (see
        // `Db::snapshot`).
        let oldest = self
            .snapshots
            .oldest()
            .map_or(w.last_seq, |s| s.min(w.last_seq));
        let job = Job {
            fs: &self.fs,
            dir: &self.dir,
            table_opts: self.table_opts,
            table_bytes: self.opts.table_bytes,
            oldest,
            bottom: version.is_bottom(out_level),
        };

        // Outputs synced, then their directory entries.
        let outputs = compaction::run(&job, pick, &mut w.next_file)?;
        if !outputs.is_empty() {
            self.fs.sync_dir(&self.dir)?;
        }
        let mut handles = Vec::with_capacity(outputs.len());
        for m in outputs {
            let path = table_path(&self.dir, m.number);
            let table = Table::open_cached(&self.fs, &path, m.number, self.cache.clone())?;
            handles.push(Arc::new(TableHandle {
                meta: manifest_meta(m),
                table,
            }));
        }

        // One edit removes the inputs and adds the outputs.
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
        edit.next_file(w.next_file);
        w.manifest.append(&edit)?;

        let gone: Vec<u64> = pick
            .upper
            .iter()
            .chain(&pick.lower)
            .map(|t| t.meta.number)
            .collect();
        self.install(|cur| {
            let mut version = (*cur.version).clone();
            while version.levels.len() <= out_level {
                version.levels.push(Vec::new());
            }
            for l in [pick.level, out_level] {
                version.levels[l].retain(|t| !gone.contains(&t.meta.number));
            }
            let lower = &mut version.levels[out_level];
            lower.extend(handles.iter().cloned());
            lower.sort_by(|a, b| a.meta.smallest.cmp(&b.meta.smallest));
            while version.levels.last().is_some_and(Vec::is_empty) {
                version.levels.pop();
            }
            SuperVersion {
                mem: Arc::clone(&cur.mem),
                imms: cur.imms.clone(),
                version: Arc::new(version),
            }
        });
        if pick.level > 0
            && let Some(t) = pick.upper.last()
        {
            if w.compact_pointers.len() <= pick.level {
                w.compact_pointers.resize(pick.level + 1, Vec::new());
            }
            w.compact_pointers[pick.level] = t.meta.largest.clone();
        }

        // Only now, with the edit durable, the inputs go. Readers pinning
        // the old version keep them open.
        for n in &gone {
            self.fs.remove(&table_path(&self.dir, *n))?;
        }
        self.fs.sync_dir(&self.dir)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Reads

    /// The block cache's total charge in bytes (slice 012): what the memory
    /// budget will charge for it. 0 when `block_cache_bytes` is 0.
    pub fn cache_usage(&self) -> u64 {
        self.cache.as_ref().map_or(0, |c| c.usage())
    }

    /// The newest visible value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let (sv, seq) = self.pin();
        get_one(&sv, seq, key)
    }

    /// [`Db::get`] for every key, as one batch.
    pub fn multi_get(&self, keys: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>> {
        let (sv, seq) = self.pin();
        lookup(&sv, seq, keys)
    }

    /// A snapshot at the current visible seq.
    //
    // Reading `visible` and registering the seq happen together under the
    // snapshot list's lock (ruling 3). That makes them atomic with respect
    // to a compaction's `oldest()` read, which takes the same lock with the
    // writer mutex held, so `visible == last_seq` throughout it:
    //
    // - If this critical section comes first, the compaction sees the
    //   snapshot and keeps every version it needs.
    // - If the compaction's comes first, the lock orders the writer's
    //   earlier `visible` store before this load, so
    //   `seq >= last_seq >= oldest`. The compaction keeps, per key, every
    //   version above `oldest` and the newest at or below it, which covers
    //   the newest at or below `seq`. Every later compaction sees the
    //   snapshot.
    //
    // Reading `visible` before taking the lock would break this: a
    // compaction with no snapshot live could run between the read and the
    // registration and drop a version visible at the stale seq.
    pub fn snapshot(&self) -> Snapshot {
        let seq = {
            let mut live = lock(&self.snapshots.live);
            let seq = self.visible.load(Ordering::Acquire);
            *live.entry(seq).or_insert(0) += 1;
            seq
        };
        Snapshot {
            seq,
            list: Arc::clone(&self.snapshots),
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
    pub fn get_at(&self, snap: &Snapshot, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let sv = self.pin().0;
        get_one(&sv, snap.seq, key)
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
        iter::scan(sources(&sv), seq, start, end, limit)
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
        iter::scan(sources(&sv), snap.seq, start, end, limit)
    }
}

/// Every source of `sv`, newest first: the memtable, the sealed memtables,
/// each L0 table, then one source per deeper level.
fn sources(sv: &SuperVersion) -> Vec<Source> {
    let mut out: Vec<Source> = std::iter::once(&sv.mem)
        .chain(&sv.imms)
        .map(Source::mem)
        .collect();
    let mut levels = sv.version.levels.iter();
    // User scans fill the block cache (slice 012 ruling, as RocksDB's
    // `ReadOptions::fill_cache` defaults to true for iterators).
    if let Some(l0) = levels.next() {
        out.extend(l0.iter().map(|t| Source::Table(t.table.iter_with(true))));
    }
    out.extend(
        levels
            .filter(|l| !l.is_empty())
            .map(|l| Source::level(l.clone(), true)),
    );
    out
}

/// The newest visible value of `key` at `snapshot`: the single-key path of
/// `Db::get` and `Db::get_at` (slice 020). It walks the memtable, the
/// sealed memtables, L0 newest first, then the one table per deeper level
/// whose bounds hold `key` (a binary search over the level's table
/// bounds), and stops at the first version found. Each table is probed in
/// the G3 steps (`Table::get_hashed`): filter, fence search, block through
/// the cache, block search. It holds only stack state, so a cached read
/// allocates nothing but the returned value; a read that misses the cache
/// adds the block buffer and its `Arc`.
fn get_one(sv: &SuperVersion, snapshot: Seq, key: &[u8]) -> Result<Option<Vec<u8>>> {
    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        if let Some((_, kind, value)) = mem.get(key, snapshot) {
            return Ok(visible(kind, value));
        }
    }
    let hash = key_hash(key);
    let mut levels = sv.version.levels.iter();
    if let Some(l0) = levels.next() {
        for t in l0.iter().filter(|t| in_range(t, key)) {
            if let Some((_, kind, value)) = t.table.get_hashed(key, hash, snapshot)? {
                return Ok(visible(kind, value));
            }
        }
    }
    for level in levels {
        let Some(t) = level_table(level, key) else {
            continue;
        };
        if let Some((_, kind, value)) = t.table.get_hashed(key, hash, snapshot)? {
            return Ok(visible(kind, value));
        }
    }
    Ok(None)
}

/// The value a found version reads as: `None` for a tombstone.
#[inline]
fn visible(kind: Kind, value: Vec<u8>) -> Option<Vec<u8>> {
    (kind == Kind::Value).then_some(value)
}

/// The only table of a sorted, non-overlapping level that can hold `key`:
/// the first whose largest key is `>= key`, if its smallest is `<= key`.
#[inline]
fn level_table<'a>(level: &'a [Arc<TableHandle>], key: &[u8]) -> Option<&'a TableHandle> {
    let ti = level.partition_point(|t| t.meta.largest.as_slice() < key);
    level
        .get(ti)
        .map(|t| &**t)
        .filter(|t| t.meta.smallest.as_slice() <= key)
}

/// Point lookups of `keys` at `snapshot`, as one batch (`Db::multi_get`):
/// the sources are resolved newest first, each for the keys still
/// unresolved. A tombstone resolves its key to `None`.
///
/// Scratch is O(1) allocations per call (slice 020, requirement 3): besides
/// the result, five buffers sized by `keys.len()` (`pending`, `hashes`,
/// `resolved`, `by_table`, `probes`), allocated once and reused with
/// `clear()` for every table and level, so none grows.
fn lookup(sv: &SuperVersion, snapshot: Seq, keys: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>> {
    let n = keys.len();
    let mut out: Vec<Option<Vec<u8>>> = vec![None; n];
    let mut pending: Vec<usize> = (0..n).collect();

    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        if pending.is_empty() {
            return Ok(out);
        }
        pending.retain(|&i| match mem.get(keys[i], snapshot) {
            Some((_, kind, value)) => {
                out[i] = visible(kind, value);
                false
            }
            None => true,
        });
    }
    if pending.is_empty() {
        return Ok(out);
    }

    let hashes: Vec<u64> = keys.iter().map(|k| key_hash(k)).collect();
    let mut resolved = vec![false; n];
    let mut probes: Vec<(BlockHandle, usize)> = Vec::with_capacity(pending.len());
    let mut by_table: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
    let mut batch = Batch {
        keys,
        hashes: &hashes,
        snapshot,
        out: &mut out,
        resolved: &mut resolved,
        probes: &mut probes,
    };

    let mut levels = sv.version.levels.iter();
    if let Some(l0) = levels.next() {
        for t in l0 {
            if pending.is_empty() {
                return Ok(out);
            }
            let cand = pending.iter().copied().filter(|&i| in_range(t, keys[i]));
            batch.probe_table(t, cand)?;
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
            let ti = level.partition_point(|t| t.meta.largest.as_slice() < keys[i]);
            level
                .get(ti)
                .filter(|t| t.meta.smallest.as_slice() <= keys[i])
                .map(|_| (ti, i))
        }));
        by_table.sort_unstable();
        for group in by_table.chunk_by(|a, b| a.0 == b.0) {
            let t = &level[group[0].0];
            batch.probe_table(t, group.iter().map(|&(_, i)| i))?;
        }
        pending.retain(|&i| !batch.resolved[i]);
    }
    Ok(out)
}

fn in_range(t: &TableHandle, key: &[u8]) -> bool {
    t.meta.smallest.as_slice() <= key && key <= t.meta.largest.as_slice()
}

/// The state of one `multi_get` batch that `probe_table` works on: the
/// keys and their hashes, the results, and the reused `probes` buffer.
struct Batch<'a> {
    keys: &'a [&'a [u8]],
    hashes: &'a [u64],
    snapshot: Seq,
    out: &'a mut [Option<Vec<u8>>],
    resolved: &'a mut [bool],
    probes: &'a mut Vec<(BlockHandle, usize)>,
}

impl Batch<'_> {
    /// Looks up the keys `cand` (indexes into `keys`) in one table, in the
    /// three steps of guardrail G3: probe the filter with each key's hash
    /// and resolve the key to a block handle (no I/O); read each block
    /// once; search it for every key that resolved to it. A key found (a
    /// value or a tombstone) is marked in `resolved`, and its value written
    /// to `out`.
    fn probe_table(&mut self, t: &TableHandle, cand: impl Iterator<Item = usize>) -> Result<()> {
        let table = &t.table;
        let (keys, hashes, snapshot) = (self.keys, self.hashes, self.snapshot);
        self.probes.clear();
        self.probes.extend(
            cand.filter(|&i| table.may_contain(hashes[i]))
                .filter_map(|i| table.resolve_get(keys[i], snapshot).map(|h| (h, i))),
        );
        // Unstable sort: `(index, i)` is unique, and the stable sort would
        // allocate a merge buffer for more than 20 keys.
        self.probes.sort_unstable_by_key(|&(h, i)| (h.index, i));
        for group in self.probes.chunk_by(|a, b| a.0.index == b.0.index) {
            // Through the block cache; a point read fills it.
            let block = table.block(group[0].0, true)?;
            for &(_, i) in group {
                if let Some((_, kind, value)) =
                    table.search_block(&block, keys[i], hashes[i], snapshot)?
                {
                    self.out[i] = visible(kind, value);
                    self.resolved[i] = true;
                }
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
    use crate::fs::SimFs;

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
            ..Options::default()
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
        };
        drop(
            ManifestWriter::create(&(Arc::new(fs.clone()) as Arc<dyn Fs>), dir, 1, &state).unwrap(),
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

    /// The payload length of table `number`'s index block, from its footer
    /// (`table.rs`: `index_len` at 0x28 of the last 64 bytes).
    fn index_len(fs: &SimFs, number: u64) -> u64 {
        let bytes = fs.read_all(&table_path(Path::new(DIR), number)).unwrap();
        let footer = &bytes[bytes.len() - 64..];
        u64::from_le_bytes(footer[0x28..0x30].try_into().unwrap())
    }

    /// The bound `MAX_BATCH_BYTES` relies on, measured: with
    /// `block_bytes = 0` (one entry per block, the most index per entry),
    /// one batch flushed alone gives at most `INDEX_BYTES_PER_BATCH_BYTE`
    /// index bytes per encoded batch byte, and no more index bytes than
    /// the memtable's `approximate_bytes`. The empty-key delete shape is
    /// the worst case and above 6×, so the claimed factor is tight.
    #[test]
    fn index_bytes_per_batch_byte_is_at_most_the_claimed_factor() {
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
            ("put of 16 KiB keys", |b, i| {
                b.put(&vec![i as u8; 16 << 10], b"");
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
                ..small()
            };
            let db = open(&fs, opts).unwrap();
            let mut batch = WriteBatch::new();
            for i in 0..200 {
                add(&mut batch, i);
            }
            db.write(&batch, false).unwrap();
            let mem_bytes = db.pin().0.mem.approximate_bytes() as u64;
            db.flush().unwrap();
            let sv = db.pin().0;
            assert_eq!(sv.version.levels[0].len(), 1, "{name}");
            let t = &sv.version.levels[0][0];
            assert_eq!(t.meta.entries, 200, "{name}");
            let index = index_len(&fs, t.meta.number);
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
        assert!(
            worst > 6.0,
            "worst measured ratio {worst}: the factor is loose"
        );
    }

    /// The entries of every table, in order, as (key, seq, kind).
    fn entries(db: &Db) -> Vec<Vec<(Vec<u8>, Seq, Kind)>> {
        let sv = db.pin().0;
        sv.version
            .levels
            .iter()
            .flatten()
            .map(|t| {
                let mut it = t.table.iter();
                let mut out = Vec::new();
                while let Some(e) = it.next().unwrap() {
                    out.push((e.key, e.seq, e.kind));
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
}
