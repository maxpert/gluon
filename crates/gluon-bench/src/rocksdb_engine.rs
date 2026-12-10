//! The RocksDB reference engine (slice 008, design 03 section 12), behind
//! the cargo feature `rocksdb`.
//!
//! The option set follows RocksDB's "Setup Options and Basic Tuning" wiki,
//! with the choices the comparison with M0 needs. Every option is listed in
//! `the design notes`; the code here is the
//! source of truth for the values.
//!
//! Decisions (the task left them open):
//!
//! - The block cache is a `HyperClockCache` (the wiki's current advice)
//!   with an automatic entry charge. Index and filter blocks live in it.
//! - I/O counts come from RocksDB statistics: read ops and bytes are the
//!   SST file reads (`last.level.read.*` plus `non.last.level.read.*`),
//!   write bytes are WAL, flush and compaction output bytes. This is the
//!   same notion as `CountingFs` (reads that reach the file system, served
//!   from the OS page cache or not), but it includes the reads that
//!   compactions do. Statistics are on, at `ExceptDetailedTimers`.
//! - `flush_and_settle` flushes the memtable, then waits for flushes and
//!   compactions to finish (`wait_for_compact` with `flush`), then polls
//!   until no compaction is pending or running.

use std::io;
use std::path::Path;
use std::thread;
use std::time::Duration;

use gluon_storage::{Error, Result};
use rocksdb::perf::{PerfContext, PerfMetric, PerfStatsLevel, set_perf_stats};
use rocksdb::statistics::{StatsLevel, Ticker};
use rocksdb::{
    BlockBasedOptions, Cache, DB, DBCompressionType, DataBlockIndexType, Direction, IteratorMode,
    Options, ReadOptions, WaitForCompactOptions, WriteBatch, WriteOptions,
};

use crate::counting_fs::IoCounts;
use crate::engine::{Engine, IoProbe};

/// The knobs that vary between runs. `Default` is the tuned reference.
#[derive(Debug, Clone)]
pub struct RocksConfig {
    /// Block cache capacity. 8 MiB leans on the OS page cache, as M0 does;
    /// 512 MiB holds the whole dataset.
    pub block_cache_bytes: usize,
    /// Memtable size: 64 MiB, as M0.
    pub write_buffer_bytes: usize,
    /// Background jobs; `None` is half the detected cores.
    pub max_background_jobs: Option<i32>,
    /// Sync the WAL on every write. Off, as M0.
    pub sync_writes: bool,
}

impl Default for RocksConfig {
    fn default() -> Self {
        RocksConfig {
            block_cache_bytes: 8 << 20,
            write_buffer_bytes: 64 << 20,
            max_background_jobs: None,
            sync_writes: false,
        }
    }
}

/// Half the cores the process may use, at least 1.
pub fn detected_background_jobs() -> i32 {
    let cores = thread::available_parallelism().map_or(2, usize::from);
    i32::try_from((cores / 2).max(1)).unwrap_or(1)
}

fn err(e: rocksdb::Error) -> Error {
    Error::Io(io::Error::other(format!("rocksdb: {e}")))
}

/// RocksDB behind [`Engine`] and [`IoProbe`].
pub struct RocksEngine {
    // Declared before `opts` so the DB drops first.
    db: DB,
    opts: Options,
    write_opts: WriteOptions,
    _cache: Cache,
}

impl std::fmt::Debug for RocksEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocksEngine").finish_non_exhaustive()
    }
}

/// The options of `cfg`, and the cache they share.
fn build_options(cfg: &RocksConfig) -> (Options, Cache) {
    let mut o = Options::default();
    o.create_if_missing(true);
    // No compression at any level: Gluon has none.
    o.set_compression_type(DBCompressionType::None);
    o.set_bottommost_compression_type(DBCompressionType::None);

    // Memtables and levels.
    o.set_write_buffer_size(cfg.write_buffer_bytes);
    o.set_max_write_buffer_number(4);
    o.set_level_compaction_dynamic_level_bytes(true);
    o.set_target_file_size_base(64 << 20);
    o.set_max_bytes_for_level_base(256 << 20);

    // Background work and writes.
    o.set_max_background_jobs(
        cfg.max_background_jobs
            .unwrap_or_else(detected_background_jobs),
    );
    o.set_bytes_per_sync(1 << 20);
    o.set_enable_pipelined_write(true);
    // Buffered I/O, as M0 (these are the defaults; stated so a change of
    // default cannot move the baseline).
    o.set_use_direct_reads(false);
    o.set_use_direct_io_for_flush_and_compaction(false);

    o.enable_statistics();
    o.set_statistics_level(StatsLevel::ExceptDetailedTimers);

    // Table format.
    let cache = Cache::new_hyper_clock_cache(cfg.block_cache_bytes, 0);
    let mut t = BlockBasedOptions::default();
    t.set_block_cache(&cache);
    t.set_block_size(4096);
    t.set_format_version(7);
    t.set_bloom_filter(10.0, false);
    t.set_whole_key_filtering(true);
    t.set_data_block_index_type(DataBlockIndexType::BinaryAndHash);
    t.set_cache_index_and_filter_blocks(true);
    t.set_pin_l0_filter_and_index_blocks_in_cache(true);
    o.set_block_based_table_factory(&t);
    (o, cache)
}

impl RocksEngine {
    /// Opens (creating it if need be) the store in `dir`.
    pub fn open(dir: &Path, cfg: &RocksConfig) -> Result<RocksEngine> {
        let (opts, cache) = build_options(cfg);
        let db = DB::open(&opts, dir).map_err(err)?;
        let mut write_opts = WriteOptions::default();
        write_opts.set_sync(cfg.sync_writes);
        write_opts.disable_wal(false);
        Ok(RocksEngine {
            db,
            opts,
            write_opts,
            _cache: cache,
        })
    }

    fn read_opts() -> ReadOptions {
        let mut r = ReadOptions::default();
        // M0 verifies every block it reads.
        r.set_verify_checksums(true);
        r
    }

    /// Flushes the memtable, then waits until flushes and compactions are
    /// done and none is pending.
    pub fn flush_and_settle(&self) -> Result<()> {
        self.db.flush().map_err(err)?;
        let mut w = WaitForCompactOptions::default();
        w.set_flush(true);
        self.db.wait_for_compact(&w).map_err(err)?;
        loop {
            let busy = [
                "rocksdb.compaction-pending",
                "rocksdb.num-running-compactions",
                "rocksdb.num-running-flushes",
                "rocksdb.mem-table-flush-pending",
                "rocksdb.estimate-pending-compaction-bytes",
            ]
            .iter()
            .map(|p| self.db.property_int_value(*p).map_err(err))
            .collect::<Result<Vec<_>>>()?
            .iter()
            .any(|v| v.unwrap_or(0) != 0);
            if !busy {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// RocksDB's own statistics dump, for the baseline write-up.
    pub fn statistics(&self) -> String {
        self.opts.get_statistics().unwrap_or_default()
    }

    /// Total size of the SST files, in bytes.
    pub fn live_sst_bytes(&self) -> u64 {
        self.db
            .property_int_value("rocksdb.total-sst-files-size")
            .ok()
            .flatten()
            .unwrap_or(0)
    }
}

impl Engine for RocksEngine {
    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.db.get_opt(key, &Self::read_opts()).map_err(err)
    }

    fn write_batch(&self, puts: &[(&[u8], &[u8])]) -> Result<()> {
        match puts {
            [] => Ok(()),
            [(k, v)] => self.db.put_opt(k, v, &self.write_opts).map_err(err),
            _ => {
                let mut b = WriteBatch::default();
                for (k, v) in puts {
                    b.put(k, v);
                }
                self.db.write_opt(b, &self.write_opts).map_err(err)
            }
        }
    }

    fn scan(&self, start: &[u8], limit: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut out = Vec::new();
        if limit == 0 {
            return Ok(out);
        }
        let it = self.db.iterator_opt(
            IteratorMode::From(start, Direction::Forward),
            Self::read_opts(),
        );
        for item in it {
            let (k, v) = item.map_err(err)?;
            out.push((k.into_vec(), v.into_vec()));
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    fn thread_reads(&self) -> (u64, u64) {
        perf_reads()
    }
}

thread_local! {
    /// This thread's view of RocksDB's thread-local perf context. Created
    /// (and counting turned on) the first time the thread asks.
    static PERF: PerfContext = {
        set_perf_stats(PerfStatsLevel::EnableCount);
        PerfContext::default()
    };
}

fn perf_reads() -> (u64, u64) {
    PERF.with(|p| {
        (
            p.metric(PerfMetric::BlockReadCount),
            p.metric(PerfMetric::BlockReadByte),
        )
    })
}

impl IoProbe for RocksEngine {
    fn counts(&self) -> IoCounts {
        let t = |x| self.opts.get_ticker_count(x);
        IoCounts {
            read_ops: t(Ticker::LastLevelReadCount) + t(Ticker::NonLastLevelReadCount),
            read_bytes: t(Ticker::LastLevelReadBytes) + t(Ticker::NonLastLevelReadBytes),
            write_ops: 0,
            write_bytes: t(Ticker::WalFileBytes)
                + t(Ticker::FlushWriteBytes)
                + t(Ticker::CompactWriteBytes),
            syncs: 0,
            dir_syncs: 0,
        }
    }
}
