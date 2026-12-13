//! The store under test, as the runners see it (slice 008).
//!
//! [`Engine`] is what the op executor needs: a point `get`, a `write_batch`
//! and a `scan` of `start` plus `limit`. M0's [`Db`] implements it; so does
//! the RocksDB reference (`rocksdb_engine`, behind the cargo feature
//! `rocksdb`). [`IoProbe`] is where a run's I/O counts come from: the
//! [`CountingFs`] for M0, and RocksDB's own statistics for RocksDB.
//!
//! Decisions (the spec left them open):
//!
//! - `write_batch` takes borrowed slices, so a one-key write copies nothing
//!   in the harness; the engine copies as it must.
//! - `scan` returns the pairs, as `Db::scan` does, so every engine pays for
//!   the copy out and the runner pages `ScanAll` the same way.
//! - Errors are `gluon_storage::Error`; the RocksDB adapter maps its own
//!   errors to `Error::Io`.

use std::fs;
use std::io;
use std::path::Path;

use gluon_storage::{Db, Result, WriteBatch};
use serde::{Deserialize, Serialize};

use crate::counting_fs::{CountingFs, IoCounts};

/// What an engine's block cache holds, and how it charges, at one moment
/// (slice 013, "cache accounting, side by side"). Fields an engine cannot
/// report are `None`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CacheReport {
    /// `gluon-clock`, `rocksdb-lru` or `rocksdb-hyperclock`.
    pub kind: String,
    /// The configured capacity.
    pub capacity_bytes: u64,
    /// Bytes charged now: Gluon `Db::cache_usage()`, RocksDB
    /// `Cache::GetUsage()`.
    pub usage_bytes: u64,
    /// RocksDB `Cache::GetPinnedUsage()`: the charge of entries a reader
    /// holds. Gluon has no such figure (it stops charging an evicted entry
    /// that a reader still holds).
    pub pinned_usage_bytes: Option<u64>,
    /// Shard count of the cache as built.
    pub shards: Option<u64>,
    /// Data-block entries held, where the engine reports it (Gluon: cached
    /// table pages).
    pub data_block_entries: Option<u64>,
    /// How an entry is charged, in words.
    pub charge_policy: String,
    /// Index and filter memory held outside the cache: RocksDB
    /// `rocksdb.estimate-table-readers-mem`; for Gluon, the filter and
    /// index pages of the live tables (the pages each table v2 keeps in
    /// memory), read from the table footers.
    pub index_filter_bytes: Option<u64>,
    /// Engine-specific detail (RocksDB's `block-cache-entry-stats`).
    pub detail: String,
    /// Gluon's entry cache (slice 025), when it is on: its counters at this
    /// moment. Its share is carved out of `capacity_bytes`, which is the
    /// whole cache pool; `usage_bytes` is the page cache's alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_cache: Option<EntryCacheReport>,
}

/// Gluon's entry cache counters (slice 025, design 04 §4): `Db::entry_cache_stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EntryCacheReport {
    /// The share, `block_cache_bytes × entry_cache_share / 100`.
    pub share_bytes: u64,
    /// Heap bytes it holds (its whole share, allocated at open).
    pub allocated_bytes: u64,
    /// Entries linked now.
    pub entries: u64,
    /// Fills that went live.
    pub fills: u64,
    /// Fills a stamp killed.
    pub killed_fills: u64,
    /// Fills dropped on a bucket of main-ring entries.
    pub dropped_fills: u64,
    /// Entries a write killed.
    pub kills: u64,
    /// Entries promoted from probation to main.
    pub promotions: u64,
    /// Fills that went straight to main on a ghost hit.
    pub ghost_hits: u64,
    /// Entries evicted from either ring.
    pub evictions: u64,
}

/// Gluon's cache accounting for a store in `db_dir` opened with a cache of
/// `capacity` bytes. The shard count is `cache::shard_count` of the
/// detected cores and the capacity, as `BlockCache::new` computes it; the
/// entry count is `Db::cache_entries` (slice 021 review).
pub fn gluon_cache_report(db: &Db, capacity: u64, db_dir: &Path) -> CacheReport {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    CacheReport {
        kind: "gluon-clock".to_string(),
        capacity_bytes: capacity,
        usage_bytes: db.cache_usage(),
        pinned_usage_bytes: None,
        shards: (capacity > 0).then(|| gluon_storage::cache::shard_count(cores, capacity) as u64),
        data_block_entries: Some(db.cache_entries()),
        charge_policy: format!(
            "one 4 KiB table v2 page per entry (its payload: a key or run page, keyed by table, \
             page and class), charged {} B (the page and its handle) + {} B per entry; an \
             evicted entry a reader still holds is no longer charged",
            gluon_storage::cache::PAGE_CHARGE,
            gluon_storage::cache::ENTRY_OVERHEAD
        ),
        index_filter_bytes: gluon_index_filter_bytes(db_dir).ok(),
        detail: String::new(),
        entry_cache: db.entry_cache_stats().map(|s| EntryCacheReport {
            share_bytes: s.share_bytes,
            allocated_bytes: s.allocated_bytes,
            entries: s.entries,
            fills: s.fills,
            killed_fills: s.killed_fills,
            dropped_fills: s.dropped_fills,
            kills: s.kills,
            promotions: s.promotions,
            ghost_hits: s.ghost_hits,
            evictions: s.evictions,
        }),
    }
}

/// A Gluon table page (table v2, slice 040).
const GTB_PAGE: u64 = gluon_storage::page::PAGE_SIZE as u64;

/// The index and filter bytes of every `*.gtb` table in `db_dir`: what a
/// Gluon table holds in memory outside the block cache. Slice 040: tables
/// are table v2, and an open table keeps its pages `[filter_first, footer)`
/// (the filter and index pages) resident, so this is that span in bytes,
/// read from each footer, the file's last page.
///
/// The footer names its own identity (object id, nonce, store and shard),
/// which seeds its checksum, so it is verified with
/// `gluon_storage::table2::parse_footer` under that identity: a damaged
/// footer is an error. So is a file that is not whole pages or too short
/// for a footer. (The engine also checks the identity against its manifest
/// when it opens a table; this harness has no manifest.)
pub fn gluon_index_filter_bytes(db_dir: &Path) -> io::Result<u64> {
    use gluon_storage::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
    use gluon_storage::table2::parse_footer;
    use std::io::{Read, Seek, SeekFrom};
    let invalid = |path: &Path, what: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {what}", path.display()),
        )
    };
    let mut total = 0u64;
    for entry in fs::read_dir(db_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("gtb") {
            continue;
        }
        let mut f = fs::File::open(&path)?;
        let len = f.metadata()?.len();
        if len < GTB_PAGE || len % GTB_PAGE != 0 {
            return Err(invalid(&path, "not whole 4 KiB pages ending in a footer"));
        }
        let pages = u32::try_from(len / GTB_PAGE)
            .map_err(|_| invalid(&path, "more pages than a table has"))?;
        f.seek(SeekFrom::Start(len - GTB_PAGE))?;
        let mut page: PageBuf = [0u8; PAGE_SIZE];
        f.read_exact(&mut page)?;
        let u64_at = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&page[at..at + 8]);
            u64::from_le_bytes(b)
        };
        let mut store_uuid = [0u8; 16];
        store_uuid.copy_from_slice(&page[0x20..0x30]);
        let mut shard = [0u8; 4];
        shard.copy_from_slice(&page[0x30..0x34]);
        // The footer's own identity: `object_id` at 0x10, `nonce` at 0x18,
        // `store_uuid` at 0x20, `origin_shard` at 0x30 (`table2.rs`).
        let identity = ObjectIdentity {
            store_uuid,
            origin_shard: u32::from_le_bytes(shard),
            object_id: u64_at(0x10),
            nonce: u64_at(0x18),
        };
        let footer = parse_footer(&page, pages, &identity)
            .map_err(|e| invalid(&path, &format!("footer: {e}")))?;
        let resident = u64::from(pages - 1)
            .checked_sub(u64::from(footer.filter_first))
            .ok_or_else(|| invalid(&path, "the filter starts past the footer"))?;
        total = total.saturating_add(resident * GTB_PAGE);
    }
    Ok(total)
}

/// A key-value store the benchmark runners can drive from many threads.
pub trait Engine: Send + Sync {
    /// The value of `key`, or `None`.
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>>;

    /// Applies every `(key, value)` put, atomically, in order. Not synced
    /// unless the engine was opened to sync every write.
    fn write_batch(&self, puts: &[(&[u8], &[u8])]) -> Result<()>;

    /// Up to `limit` live pairs with key `>= start`, in key order.
    fn scan(&self, start: &[u8], limit: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>>;

    /// Cumulative `(read ops, read bytes)` the calling thread has done
    /// inside this engine's calls, so the runner can tell the reads a query
    /// made from those of flushes and compactions. M0 reads the
    /// `CountingFs` thread tally; RocksDB reads its per-thread `PerfContext`
    /// (`block_read_count` and `block_read_byte`). Both count reads that
    /// reach the file system, whether or not the OS page cache serves them.
    fn thread_reads(&self) -> (u64, u64);

    /// The block cache's accounting now. The default reports nothing.
    fn cache_report(&self) -> CacheReport {
        CacheReport::default()
    }
}

/// A source of cumulative I/O counters. A run's I/O is the difference
/// between two reads.
pub trait IoProbe: Send + Sync {
    /// The counters now.
    fn counts(&self) -> IoCounts;
}

impl IoProbe for CountingFs {
    fn counts(&self) -> IoCounts {
        CountingFs::counts(self)
    }
}

impl Engine for Db {
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        Db::get(self, key)
    }

    fn write_batch(&self, puts: &[(&[u8], &[u8])]) -> Result<()> {
        match puts {
            [] => Ok(()),
            // One put is `Db::put`, as the M0 baseline ran it.
            [(k, v)] => Db::put(self, k, v).map(|_| ()),
            _ => {
                let mut b = WriteBatch::new();
                for (k, v) in puts {
                    b.put(k, v);
                }
                // `Db` does not expose its `sync_writes` setting, so a
                // multi-key batch is not synced. The runners only issue
                // one-key writes, which take the `put` arm above.
                Db::write(self, &b, false).map(|_| ())
            }
        }
    }

    fn scan(&self, start: &[u8], limit: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        Db::scan(self, start, None, limit)
    }

    fn thread_reads(&self) -> (u64, u64) {
        crate::counting_fs::thread_read_counts()
    }
}
