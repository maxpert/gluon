//! The RocksDB reference engine (slice 008, design 03 section 12), behind
//! the cargo feature `rocksdb`.
//!
//! Slice 013 set the options to the parity table of
//! `the design notes`; every option is listed in
//! `the design notes`. The code here is the source
//! of truth for the values.
//!
//! Decisions (the slices left them open):
//!
//! - The block cache is `LRUCache` or `HyperClockCache` (with an automatic
//!   entry charge), chosen by [`RocksConfig::cache_kind`]; both with
//!   RocksDB's default shard bits and metadata charge policy
//!   (`kFullChargeCacheMetadata`). Index and filter blocks live outside it
//!   (`cache_index_and_filter_blocks = false`), as Gluon's do.
//! - Levels are static (`level_compaction_dynamic_level_bytes = false`), so
//!   L1 is 256 MiB and each level 10x the one above, as in Gluon. RocksDB's
//!   default (dynamic) would put the data in the last level instead.
//! - `max_auto_readahead_size` has no setter in the `rocksdb` crate; it is
//!   set through RocksDB's own option string parser
//!   (`block_based_table_factory={max_auto_readahead_size=0}`), which
//!   clones the table factory built above and changes that one field.
//! - I/O counts come from RocksDB statistics: read ops and bytes are the
//!   SST file reads (`last.level.read.*` plus `non.last.level.read.*`),
//!   write bytes are WAL, flush and compaction output bytes. Statistics
//!   are on, at `ExceptDetailedTimers`.
//! - `flush_and_settle` flushes the memtable, then waits for flushes and
//!   compactions to finish (`wait_for_compact` with `flush`), then polls
//!   until no compaction is pending or running.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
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
use crate::engine::{CacheReport, Engine, IoProbe};

/// Which RocksDB block cache implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocksCacheKind {
    /// `LRUCache`: sharded LRU under a per-shard mutex, RocksDB's default.
    Lru,
    /// `HyperClockCache` with an automatic entry charge
    /// (`AutoHyperClockCache`): CLOCK without a lock on the hit path.
    HyperClock,
}

impl RocksCacheKind {
    /// `lru` or `hyperclock`, as `--rocks-cache` spells it.
    pub fn name(self) -> &'static str {
        match self {
            RocksCacheKind::Lru => "lru",
            RocksCacheKind::HyperClock => "hyperclock",
        }
    }
}

impl std::str::FromStr for RocksCacheKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "lru" => Ok(RocksCacheKind::Lru),
            "hyperclock" => Ok(RocksCacheKind::HyperClock),
            _ => Err(format!("unknown RocksDB cache {s:?} (lru or hyperclock)")),
        }
    }
}

/// The knobs that vary between runs. `Default` is the slice 013 parity
/// configuration: direct I/O on, readahead off, a HyperClock cache.
#[derive(Debug, Clone)]
pub struct RocksConfig {
    /// Block cache capacity.
    pub block_cache_bytes: usize,
    /// Block cache implementation.
    pub cache_kind: RocksCacheKind,
    /// Memtable size: 64 MiB, as Gluon.
    pub write_buffer_bytes: usize,
    /// Background jobs; `None` is half the detected cores.
    pub max_background_jobs: Option<i32>,
    /// Sync the WAL on every write. Off, as Gluon by default.
    pub sync_writes: bool,
    /// `use_direct_reads` and `use_direct_io_for_flush_and_compaction`:
    /// table reads, flush and compaction bypass the OS file cache (on macOS
    /// RocksDB does this with `F_NOCACHE`). The WAL stays buffered.
    pub direct_io: bool,
    /// Keep RocksDB's default readahead (`max_auto_readahead_size` 256 KiB,
    /// `compaction_readahead_size` 2 MiB). When false both are 0, as Gluon
    /// has no readahead. Only the reference rows of YCSB E and the load
    /// turn it on.
    pub default_readahead: bool,
    /// RocksDB's row cache (`Options::set_row_cache`): an LRU cache of this
    /// many bytes holding whole rows, beside the block cache. 0 is off.
    pub row_cache_bytes: usize,
}

impl Default for RocksConfig {
    fn default() -> Self {
        RocksConfig {
            block_cache_bytes: 8 << 20,
            cache_kind: RocksCacheKind::HyperClock,
            write_buffer_bytes: 64 << 20,
            max_background_jobs: None,
            sync_writes: false,
            direct_io: true,
            default_readahead: false,
            row_cache_bytes: 0,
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
    // Declared before the options so the DB drops first.
    db: DB,
    opts: Options,
    _base_opts: Options,
    write_opts: WriteOptions,
    cache: Cache,
    /// Kept alive beside the options that share it.
    _row_cache: Option<Cache>,
    cfg: RocksConfig,
    dir: PathBuf,
}

impl std::fmt::Debug for RocksEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocksEngine")
            .field("cfg", &self.cfg)
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

/// The options of `cfg`, the options they were derived from (kept alive
/// with them), and the cache they share.
fn build_options(cfg: &RocksConfig) -> Result<(Options, Options, Cache, Option<Cache>)> {
    let mut o = Options::default();
    o.create_if_missing(true);
    // No compression at any level: Gluon has none.
    o.set_compression_type(DBCompressionType::None);
    o.set_bottommost_compression_type(DBCompressionType::None);

    // Memtables: one active plus at most one sealed, as Gluon.
    o.set_write_buffer_size(cfg.write_buffer_bytes);
    o.set_max_write_buffer_number(2);
    // Levels, as Gluon: L0 trigger 4, base 256 MiB, x10, 64 MiB files.
    o.set_level_zero_file_num_compaction_trigger(4);
    o.set_level_compaction_dynamic_level_bytes(false);
    o.set_max_bytes_for_level_base(256 << 20);
    o.set_max_bytes_for_level_multiplier(10.0);
    o.set_target_file_size_base(64 << 20);

    // Background work and writes.
    o.set_max_background_jobs(
        cfg.max_background_jobs
            .unwrap_or_else(detected_background_jobs),
    );
    o.set_bytes_per_sync(1 << 20);
    o.set_enable_pipelined_write(true);
    // The OS file cache: bypassed for table reads, flush and compaction
    // when `direct_io`, else buffered. Stated either way, so a change of
    // default cannot move the baseline.
    o.set_use_direct_reads(cfg.direct_io);
    o.set_use_direct_io_for_flush_and_compaction(cfg.direct_io);
    if !cfg.default_readahead {
        o.set_compaction_readahead_size(0);
    }

    o.enable_statistics();
    o.set_statistics_level(StatsLevel::ExceptDetailedTimers);

    // Table format.
    let cache = match cfg.cache_kind {
        RocksCacheKind::Lru => Cache::new_lru_cache(cfg.block_cache_bytes),
        RocksCacheKind::HyperClock => Cache::new_hyper_clock_cache(cfg.block_cache_bytes, 0),
    };
    let mut t = BlockBasedOptions::default();
    t.set_block_cache(&cache);
    t.set_block_size(4096);
    t.set_format_version(7);
    t.set_bloom_filter(10.0, false);
    t.set_whole_key_filtering(true);
    t.set_data_block_index_type(DataBlockIndexType::BinaryAndHash);
    // Index and filter blocks are held per table, outside the cache.
    t.set_cache_index_and_filter_blocks(false);
    t.set_pin_l0_filter_and_index_blocks_in_cache(false);
    o.set_block_based_table_factory(&t);
    let row_cache = (cfg.row_cache_bytes > 0).then(|| Cache::new_lru_cache(cfg.row_cache_bytes));
    if let Some(rc) = &row_cache {
        o.set_row_cache(rc);
    }

    let derived = if cfg.default_readahead {
        o.get_options_from_string("")
    } else {
        o.get_options_from_string("block_based_table_factory={max_auto_readahead_size=0}")
    }
    .map_err(err)?;
    Ok((derived, o, cache, row_cache))
}

impl RocksEngine {
    /// Opens (creating it if need be) the store in `dir`.
    pub fn open(dir: &Path, cfg: &RocksConfig) -> Result<RocksEngine> {
        let (opts, base, cache, row_cache) = build_options(cfg)?;
        let db = DB::open(&opts, dir).map_err(err)?;
        let mut write_opts = WriteOptions::default();
        write_opts.set_sync(cfg.sync_writes);
        write_opts.disable_wal(false);
        Ok(RocksEngine {
            db,
            opts,
            _base_opts: base,
            write_opts,
            cache,
            _row_cache: row_cache,
            cfg: cfg.clone(),
            dir: dir.to_path_buf(),
        })
    }

    fn read_opts() -> ReadOptions {
        let mut r = ReadOptions::default();
        // Gluon verifies every block it reads.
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

    /// Compacts the whole key range to RocksDB's settled shape (the
    /// `--settle compact` option), then waits until nothing is pending.
    pub fn compact_and_settle(&self) -> Result<()> {
        self.flush_and_settle()?;
        self.db.compact_range(None::<&[u8]>, None::<&[u8]>);
        self.flush_and_settle()
    }

    /// `(files, entries)` per level, level 0 first, from the live files.
    pub fn level_shape(&self) -> Result<Vec<(u64, u64)>> {
        let mut levels: Vec<(u64, u64)> = Vec::new();
        for f in self.db.live_files().map_err(err)? {
            let l = usize::try_from(f.level).unwrap_or(0);
            if levels.len() <= l {
                levels.resize(l + 1, (0, 0));
            }
            levels[l].0 += 1;
            levels[l].1 += f.num_entries;
        }
        Ok(levels)
    }

    /// RocksDB's own statistics dump, for the baseline write-up.
    pub fn statistics(&self) -> String {
        self.opts.get_statistics().unwrap_or_default()
    }

    /// Total size of the SST files, in bytes.
    pub fn live_sst_bytes(&self) -> u64 {
        self.int_property("rocksdb.total-sst-files-size")
            .unwrap_or(0)
    }

    /// An integer DB property, `None` if RocksDB has none by that name.
    pub fn int_property(&self, name: &str) -> Option<u64> {
        self.db.property_int_value(name).ok().flatten()
    }

    /// A string DB property, `None` if RocksDB has none by that name.
    pub fn property(&self, name: &str) -> Option<String> {
        self.db.property_value(name).ok().flatten()
    }

    /// The configuration the store was opened with.
    pub fn config(&self) -> &RocksConfig {
        &self.cfg
    }

    /// The options RocksDB applied, as it persisted them: the newest
    /// `OPTIONS-*` file of the store (RocksDB writes one on every open).
    /// `key=value` lines, with `[section]` headers.
    pub fn applied_options(&self) -> io::Result<String> {
        let newest = fs::read_dir(&self.dir)?
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let n: u64 = name.strip_prefix("OPTIONS-")?.parse().ok()?;
                Some((n, e.path()))
            })
            .max_by_key(|(n, _)| *n)
            .ok_or_else(|| io::Error::other("no OPTIONS file"))?;
        fs::read_to_string(newest.1)
    }

    /// The value of `key` in `section` of [`applied_options`]
    /// (`DBOptions`, `CFOptions "default"`, `TableOptions/BlockBasedTable
    /// "default"`).
    ///
    /// [`applied_options`]: RocksEngine::applied_options
    pub fn applied_option(&self, section: &str, key: &str) -> Option<String> {
        option_in(&self.applied_options().ok()?, section, key)
    }

    /// The block cache's shard count as RocksDB built it: the
    /// `num_shard_bits` its `LOG` prints for the table factory's
    /// `block_cache_options` on open.
    pub fn cache_shard_bits(&self) -> Option<u32> {
        let log = fs::read_to_string(self.dir.join("LOG")).ok()?;
        log_shard_bits(&log)
    }

    /// The block cache's name in RocksDB's `LOG` (`LRUCache`,
    /// `HyperClockCache`, ...).
    pub fn cache_name(&self) -> Option<String> {
        let log = fs::read_to_string(self.dir.join("LOG")).ok()?;
        log.lines().find_map(|l| {
            let v = l.trim().strip_prefix("block_cache_name:")?;
            Some(v.trim().to_string())
        })
    }
}

/// `key` in `section` of an `OPTIONS` file.
pub fn option_in(text: &str, section: &str, key: &str) -> Option<String> {
    let header = format!("[{section}]");
    let mut inside = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            inside = t == header;
            continue;
        }
        if inside
            && let Some((k, v)) = t.split_once('=')
            && k.trim() == key
        {
            return Some(v.trim().to_string());
        }
    }
    None
}

/// `num_shard_bits` of the first `block_cache_options` block of a `LOG`.
pub fn log_shard_bits(log: &str) -> Option<u32> {
    let mut seen = false;
    for line in log.lines() {
        let t = line.trim();
        if t.starts_with("block_cache_options:") {
            seen = true;
        } else if seen && let Some(v) = t.strip_prefix("num_shard_bits :") {
            return v.trim().parse().ok();
        }
    }
    None
}

/// The `DataBlock(count,...)` count of a `rocksdb.block-cache-entry-stats`
/// string, if the string was collected by this call.
///
/// RocksDB re-collects the stats at most every 10 s on a foreground call
/// and otherwise returns the last collection, with `last_copies` counting
/// the reuses; a reused collection describes an earlier cache, so it gives
/// `None`. A fresh collection with no data block gives `Some(0)`.
pub fn entry_stats_data_blocks(stats: &str) -> Option<u64> {
    let copies: u64 = stats
        .split("last_copies:")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    if copies != 0 {
        return None;
    }
    let Some(at) = stats.find("DataBlock(") else {
        return Some(0);
    };
    let rest = &stats[at + "DataBlock(".len()..];
    rest.split(',').next()?.trim().parse().ok()
}

impl RocksEngine {
    /// `rocksdb.block-cache-entry-stats` and its data-block count, taken
    /// from a fresh collection. The `rocksdb` crate exposes no live entry
    /// count, and RocksDB re-collects this property at most every 10 s on
    /// a foreground call (a read inside that window returns the earlier
    /// collection, with `last_copies` > 0, which describes an older
    /// cache). So this polls until a collection is fresh; the report is
    /// taken after the timed region, so the wait is not measured. If no
    /// fresh collection arrives in about 16 s the count is `None`.
    ///
    /// With `GLUON_BENCH_ROCKS_FRESH_STATS=0` in the environment the poll is
    /// skipped: one read of the property, and the count only if that read
    /// happens to be fresh (usually `None`). That saves up to 16 s per
    /// report on runs that do not need the count.
    fn fresh_entry_stats(&self) -> (String, Option<u64>) {
        if std::env::var_os("GLUON_BENCH_ROCKS_FRESH_STATS").is_some_and(|v| v == "0") {
            let detail = self
                .property("rocksdb.block-cache-entry-stats")
                .unwrap_or_default();
            let n = entry_stats_data_blocks(&detail);
            return (detail, n);
        }
        let mut detail = String::new();
        for _ in 0..32 {
            detail = self
                .property("rocksdb.block-cache-entry-stats")
                .unwrap_or_default();
            if let Some(n) = entry_stats_data_blocks(&detail) {
                return (detail, Some(n));
            }
            if !detail.contains("last_copies:") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        (detail, None)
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

    fn cache_report(&self) -> CacheReport {
        let (mut detail, entries) = self.fresh_entry_stats();
        if let Some(rc) = &self._row_cache {
            let t = |x| self.opts.get_ticker_count(x);
            detail.push_str(&format!(
                "\nrow_cache capacity={} usage={} hit={} miss={}",
                self.cfg.row_cache_bytes,
                rc.get_usage(),
                t(Ticker::RowCacheHit),
                t(Ticker::RowCacheMiss)
            ));
        }
        CacheReport {
            kind: format!("rocksdb-{}", self.cfg.cache_kind.name()),
            capacity_bytes: self.cfg.block_cache_bytes as u64,
            usage_bytes: self.cache.get_usage() as u64,
            pinned_usage_bytes: Some(self.cache.get_pinned_usage() as u64),
            shards: self.cache_shard_bits().map(|b| 1u64 << b),
            data_block_entries: entries,
            charge_policy: match self.cfg.cache_kind {
                RocksCacheKind::Lru => {
                    "kFullChargeCacheMetadata: block charge + LRUHandle (sizeof - 1 + 16 B key)"
                }
                RocksCacheKind::HyperClock => {
                    "kFullChargeCacheMetadata: block charge + 64 B per table slot"
                }
            }
            .to_string(),
            index_filter_bytes: self.int_property("rocksdb.estimate-table-readers-mem"),
            detail,
            entry_cache: None,
        }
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
