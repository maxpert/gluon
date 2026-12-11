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
    /// Data-block entries held, where the engine reports it.
    pub data_block_entries: Option<u64>,
    /// How an entry is charged, in words.
    pub charge_policy: String,
    /// Index and filter memory held outside the cache: RocksDB
    /// `rocksdb.estimate-table-readers-mem`; for Gluon, the index and
    /// filter payload bytes of the live tables (the blocks each table keeps
    /// in memory), read from the table footers.
    pub index_filter_bytes: Option<u64>,
    /// Engine-specific detail (RocksDB's `block-cache-entry-stats`).
    pub detail: String,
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
            "the bytes the cached block holds (its payload, copied out of an aligned uncached read, \
             or its framed block as read) + {} B per entry; an evicted entry a reader still holds \
             is no longer charged",
            gluon_storage::cache::ENTRY_OVERHEAD
        ),
        index_filter_bytes: gluon_index_filter_bytes(db_dir).ok(),
        detail: String::new(),
    }
}

/// Size of a Gluon table footer (`gluon-storage` `table.rs`).
const GTB_FOOTER: u64 = 64;

/// The index and filter payload bytes of every `*.gtb` table in `db_dir`,
/// read from each footer (`filter_len` at 0x18 and `index_len` at 0x28,
/// little-endian `u64`): the blocks a Gluon table holds in memory outside
/// the block cache. A file too short for a footer is an error; the lengths
/// are not otherwise checked (the engine does that when it opens a table).
pub fn gluon_index_filter_bytes(db_dir: &Path) -> io::Result<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut total = 0u64;
    for entry in fs::read_dir(db_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("gtb") {
            continue;
        }
        let mut f = fs::File::open(&path)?;
        let len = f.metadata()?.len();
        if len < GTB_FOOTER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: shorter than a footer", path.display()),
            ));
        }
        f.seek(SeekFrom::Start(len - GTB_FOOTER))?;
        let mut footer = [0u8; GTB_FOOTER as usize];
        f.read_exact(&mut footer)?;
        let word = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&footer[at..at + 8]);
            u64::from_le_bytes(b)
        };
        total = total.saturating_add(word(0x18)).saturating_add(word(0x28));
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
