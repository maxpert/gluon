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

use gluon_storage::{Db, Result, WriteBatch};

use crate::counting_fs::{CountingFs, IoCounts};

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
