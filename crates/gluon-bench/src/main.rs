//! `gluon-bench`: `load`, `run <workload>` and `report` (slice 007).
//!
//! Also `profile-fold` and `profile-report`, which `scripts/profile` calls
//! to turn a `sample` capture into folded stacks and into the top frames
//! and lock-wait time per op.

mod helper;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use gluon_bench::counting_fs::CountingFs;
use gluon_bench::engine::{CacheReport, Engine, IoProbe, gluon_cache_report};
use gluon_bench::histogram::LatencySummary;
use gluon_bench::process;
use gluon_bench::profile::{fold_sample_output, lock_wait, top_self_frames};
use gluon_bench::record::{RunRecord, format_table};
use gluon_bench::runner::{OpCounts, RunReport, run_engine};
use gluon_bench::threaded::{
    Span, ThreadedReport, Threads, format_scaling, run_threaded_engine_detailed, scaling_rows,
    split_ops, writer_stream,
};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, load_ops,
};
use gluon_storage::budget;
use gluon_storage::compress::Codec;
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::StdFs;
use gluon_storage::fs::gate::IoStats;
use gluon_storage::{Db, Options};
use serde::{Deserialize, Serialize};

const USAGE: &str = "\
gluon-bench: benchmark harness for the Gluon M0 engine (buffered I/O)

USAGE:
  gluon-bench load --dir DIR [options]            bulk fill, then flush
  gluon-bench run <workload> --dir DIR [options]  run a workload on a loaded DIR
  gluon-bench report [FILE...]                    tables from JSON-line output (stdin if no FILE)
  gluon-bench profile-fold SAMPLE_FILE            macOS `sample` output -> folded stacks (stdout)
  gluon-bench profile-report FOLDED --ops N [--interval-ns I] [--top 5]

WORKLOADS: ycsb-a ycsb-b ycsb-c ycsb-d ycsb-e ycsb-f fillrandom readrandom readmissing scanall

DATASET (load and run; run defaults to what load recorded in DIR/bench-meta.json):
  --keys N (1000000)  --key-size B (16)  --value-size B (100)  --seed S (1)
LOAD:
  --order sequential|random (sequential)
RUN:
  --ops N (1000000)  --dist uniform|zipf (zipf)  --theta T (0.99)  --scan-len N (100)
  --readers N --writers M   threaded run; reads on N threads, writes on M threads.
                            Writes the workload itself brings are dropped when M is 0.
                            A read-only workload with M > 0 gets fillrandom (its own seed) as its writes.
                            The writers are paced against the readers' progress.
  --write-ops N             writes for the writers of a read-only workload (default: 5% of --ops);
                            also cuts a workload's own writes to the first N
ENGINE (sizes take K/M/G suffixes):
  --memtable-bytes --wal-segment-bytes --block-bytes --table-bytes
  --l0-trigger --level-base-bytes --level-multiplier --sync-writes
  --gluon-background inline|threads  (threads) where Gluon flushes and compacts; RocksDB
                            always uses background threads
  --max-imms N (2)  --l0-stop-trigger N (20)   Gluon write-stall limits
  --key-page-share P        Gluon: the percent of the block cache key pages with runs may
                            hold protected (default 50; slices 043, 061)
  --meta-page-share P       Gluon: the percent of each block cache shard paged index and
                            filter pages may hold at the Meta priority (default 50; slice 050)
  --metadata-limit B        Gluon: caps the metadata share at B bytes (a test and bench knob,
                            below the 16 MiB floor allowed; slice 050)
  --entry-cache-share P     Gluon: the entry cache's percent of --block-cache, carved out of
                            it (default 0, off; at most 50, at least 4M; slice 025). The
                            cache report adds the entry cache's counters
  --read-gap G              Gluon: the reader gap in pages, 0..=63 (default 1; slice 044a);
                            the writer's run cap is min(G + 1, 64)
  --adaptive-io on|off      Gluon: the adaptive I/O controller (default on; slice 046). The
                            meta line's io object holds io_stats at the end of the warm-up
                            and of the run; stderr gets one adaptive-io: line per run
  --wire-frames on|off      Gluon: block cache frames from a frame arena wired slab by slab
                            (default on; slice 054); off boxes each frame, as before
  --lean-pages on|off       Gluon: Options::lean_pages (default on; slice 060): seq 0 at the
                            bottom and no empty vend column
  --inline-value-max C      Gluon: the inline cutoff C of table v2 (default 1024; 0..=2048)
  --old-inline-max O        Gluon: the inline cutoff O for older versions (default 0; 0..=C)
  --value-layout runs|interleaved
                            Gluon: Options::value_layout (default interleaved; design 06
                            §I.6)
  --ilv-max-back N          Gluon: the interleaved layout's max_back, 1..=16 (default 4);
                            not with --value-layout runs
  --ilv-get-pages N         Gluon: Options::interleave_get_pages, 1..=64 (default 8)
  --codec none|simdlz       Gluon: compression.codec (default simdlz)
  --bottommost-codec none|simdlz
                            Gluon: compression.bottommost_codec (default unset: the same
                            as --codec)
  --min-value-bytes N       Gluon: compression.min_value_bytes, 64..=65536 (default 512)
  --compression-threads N   Gluon: compression.threads, 1..=16 (default 4)
  --decoder-contexts N      Gluon: compression.decoder_contexts, 1..=64 (default 8)
                            Every knob above is recorded in the meta line's settings.
                            The defaults before slice FLIP1: --value-layout runs
                            --inline-value-max 512 --lean-pages off --codec none; before
                            slice DEF1: --l0-stop-trigger 12 --compression-threads 2
  --memory-budget SIZE      Gluon's memory budget (default: its shares plus the minimums:
                            memtable-bytes x (max-imms + 1) + block cache + background
                            reserve + 16M of metadata, at least 256M); the meta line
                            records it with rss_before_open, rss_after_open and
                            peak_rss_bytes
  --warmup-pct P (10)       untimed warm-up before the timed pass: P% of --ops, drawn
                            from the same workload with its own seed (0 turns it off)
  --warmup-scan             warm up with one full user scan of the key space instead
                            (both engines' user scans fill their block cache)
  --cache-trace FILE        Gluon: record every block cache get (hit or miss) and insert
                            from the warm-up to the end of the run into FILE (24 bytes an
                            event, a mark between warm-up and run) and FILE.json (the run's
                            counts); for `cache_replay`
ENGINE SELECTION:
  --engine gluon|rocksdb    (gluon) rocksdb needs a build with --features rocksdb
  --block-cache SIZE        (8M) block cache capacity, either engine
  --uncached                bypass the OS file cache: Gluon StdFs::uncached() (tables),
                            RocksDB use_direct_reads + use_direct_io_for_flush_and_compaction
  --rocks-cache lru|hyperclock  (hyperclock) RocksDB block cache implementation
  --rocks-row-cache SIZE    (0, off) RocksDB row cache: an LRU cache of SIZE bytes beside the
                            block cache (--block-cache stays the block cache alone); the
                            meta line records row_cache_bytes
  --rocks-default-readahead keep RocksDB's default readahead (reference rows only);
                            otherwise max_auto_readahead_size = compaction_readahead_size = 0
  --rocks-jobs N            RocksDB background jobs (default: half the cores)
  --settle none|levels|compact  (none) how to settle the store after the load flush (load)
                            or before the warm-up (run); the meta line records which ran,
                            and always l0_files, l0_entries, files_per_level, entries_per_level
                              none     no extra step. Gluon: the load's flush only. RocksDB:
                                       flush, then wait until no flush or compaction is pending
                              levels   Gluon: flush, then compact(): L0 into L1, then the
                                       triggers until no level is over its target.
                                       RocksDB: as none (the wait lets its triggers finish)
                              compact  Gluon: flush, then compact_all(): every table into the
                                       deepest level. RocksDB: flush, compact_range over all
                                       keys, then wait as none
OUTPUT:
  --out FILE   append JSON lines to FILE instead of printing them
";

type Failure = String;

/// Parsed `--flag value` pairs and positional arguments.
struct Args {
    flags: HashMap<String, String>,
    positional: Vec<String>,
}

const BOOL_FLAGS: &[&str] = &[
    "sync-writes",
    "uncached",
    "rocks-default-readahead",
    "warmup-scan",
];

impl Args {
    fn parse(args: &[String]) -> Result<Args, Failure> {
        let mut flags = HashMap::new();
        let mut positional = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                let value = if BOOL_FLAGS.contains(&name) {
                    "true".to_string()
                } else {
                    it.next()
                        .ok_or_else(|| format!("--{name} needs a value"))?
                        .clone()
                };
                flags.insert(name.to_string(), value);
            } else {
                positional.push(a.clone());
            }
        }
        Ok(Args { flags, positional })
    }

    fn take(&mut self, name: &str) -> Option<String> {
        self.flags.remove(name)
    }

    fn num(&mut self, name: &str) -> Result<Option<u64>, Failure> {
        self.take(name)
            .map(|v| parse_size(&v).map_err(|e| format!("--{name}: {e}")))
            .transpose()
    }

    fn float(&mut self, name: &str) -> Result<Option<f64>, Failure> {
        self.take(name)
            .map(|v| {
                v.parse()
                    .map_err(|_| format!("--{name}: not a number: {v}"))
            })
            .transpose()
    }

    fn finish(self) -> Result<(), Failure> {
        match self.flags.keys().min() {
            Some(k) => Err(format!("unknown option --{k}")),
            None => Ok(()),
        }
    }
}

/// `1000`, `64K`, `64M`, `4G` (powers of 1024).
fn parse_size(s: &str) -> Result<u64, String> {
    let (digits, mult) = match s.chars().last() {
        Some('K' | 'k') => (&s[..s.len() - 1], 1u64 << 10),
        Some('M' | 'm') => (&s[..s.len() - 1], 1 << 20),
        Some('G' | 'g') => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(mult))
        .ok_or_else(|| format!("not a size: {s}"))
}

fn to_usize(v: u64, what: &str) -> Result<usize, Failure> {
    usize::try_from(v).map_err(|_| format!("{what} is too large"))
}

// ---------------------------------------------------------------------------
// Dataset metadata

/// What `load` recorded, so `run` uses the same key space.
#[derive(Serialize, Deserialize)]
struct Meta {
    key_count: u64,
    key_size: u64,
    value_size: u64,
    seed: u64,
}

fn meta_path(dir: &Path) -> PathBuf {
    dir.join("bench-meta.json")
}

fn read_meta(dir: &Path) -> Option<Meta> {
    serde_json::from_slice(&fs::read(meta_path(dir)).ok()?).ok()
}

/// `--gluon-background`: `threads` (the default, as RocksDB) or `inline`.
fn parse_background(v: &str) -> Result<Background, Failure> {
    match v {
        "threads" => Ok(Background::Threads),
        "inline" => Ok(Background::Inline),
        b => Err(format!(
            "--gluon-background: unknown mode {b:?} (inline or threads)"
        )),
    }
}

fn background_name(b: Background) -> &'static str {
    match b {
        Background::Inline => "inline",
        Background::Threads => "threads",
        Background::Manual => "manual",
    }
}

fn engine_options(a: &mut Args) -> Result<Options, Failure> {
    let mut o = Options::default();
    if let Some(v) = a.num("memtable-bytes")? {
        o.memtable_bytes = to_usize(v, "--memtable-bytes")?;
    }
    if let Some(v) = a.num("wal-segment-bytes")? {
        o.wal_segment_bytes = v;
    }
    if let Some(v) = a.num("block-bytes")? {
        o.block_bytes = to_usize(v, "--block-bytes")?;
    }
    if let Some(v) = a.num("table-bytes")? {
        o.table_bytes = v;
    }
    if let Some(v) = a.num("l0-trigger")? {
        o.l0_compaction_trigger = to_usize(v, "--l0-trigger")?;
    }
    if let Some(v) = a.num("level-base-bytes")? {
        o.level_base_bytes = v;
    }
    if let Some(v) = a.num("level-multiplier")? {
        o.level_multiplier = v;
    }
    o.sync_writes = a.take("sync-writes").is_some();
    if let Some(v) = a.take("gluon-background") {
        o.background = parse_background(&v)?;
    }
    if let Some(v) = a.num("max-imms")? {
        o.max_imms = to_usize(v, "--max-imms")?;
    }
    if let Some(v) = a.num("l0-stop-trigger")? {
        o.l0_stop_trigger = to_usize(v, "--l0-stop-trigger")?;
    }
    Ok(o)
}

/// The store a command runs against: an engine, where its I/O counts come
/// from, and how to make a load durable.
struct Store {
    engine: Arc<dyn Engine>,
    probe: Arc<dyn IoProbe>,
    /// The record's `engine` field.
    name: String,
    /// Flush to tables, and for RocksDB wait for compactions to settle.
    flush: Box<dyn Fn() -> Result<(), Failure>>,
    /// The LSM shape now: files and entries per level.
    shape: Box<dyn Fn() -> Shape>,
    /// The block cache's accounting now.
    cache: Box<dyn Fn() -> CacheReport>,
    /// The settings the engine runs with, as `(name, value)`: for RocksDB,
    /// read back from the `OPTIONS` file it persisted on open.
    settings: Vec<(String, String)>,
    /// `uncached` or `buffered`: the record's `io_mode`.
    io_mode: &'static str,
    /// The I/O alignment detected on the store directory's file system,
    /// `(offset, memory)`; `None` if detection failed.
    io_alignment: Option<(u64, u64)>,
    /// `--settle`.
    settle: Settle,
    /// Gluon only: the `Db`, closed by [`Store::close`].
    gluon_db: Option<Arc<Db>>,
    /// Gluon only: `--gluon-background`, `--max-imms`, `--l0-stop-trigger`.
    gluon_opts: Option<(String, u64, u64)>,
}

impl Store {
    /// Stops the store's background threads and reports a failed step.
    /// RocksDB closes on drop.
    fn close(self) -> Result<(), Failure> {
        let Store {
            engine,
            probe,
            flush,
            shape,
            cache,
            gluon_db,
            ..
        } = self;
        // The closures and the engine handle each hold a clone of the `Db`.
        drop((engine, probe, flush, shape, cache));
        match gluon_db {
            None => Ok(()),
            Some(db) => match Arc::try_unwrap(db) {
                Ok(db) => db.close().map_err(|e| format!("close: {e}")),
                Err(_) => Err("close: the store is still shared".to_string()),
            },
        }
    }
}

/// Which engine, and its own options.
#[derive(Debug, Clone, PartialEq)]
struct EngineSel {
    rocksdb: bool,
    block_cache: u64,
    uncached: bool,
    /// `lru` or `hyperclock`.
    rocks_cache: String,
    rocks_default_readahead: bool,
    /// `--rocks-row-cache`: RocksDB's row cache bytes; 0 is off.
    rocks_row_cache: u64,
    rocks_jobs: Option<u64>,
    /// `--settle`: what to do after the load flush or before the warm-up.
    settle: Settle,
    /// `--memory-budget`: Gluon's budget; `None` for [`default_budget`].
    memory_budget: Option<u64>,
    /// `--key-page-share`: Gluon's `Options::key_page_share` (slice 043,
    /// experiment S1); `None` for its default.
    key_page_share: Option<u8>,
    /// `--meta-page-share`: Gluon's `Options::meta_page_share` (slice 050);
    /// `None` for its default.
    meta_page_share: Option<u8>,
    /// `--metadata-limit`: Gluon's `Options::metadata_limit` (slice 050);
    /// `None` leaves the share as the budget makes it.
    metadata_limit: Option<u64>,
    /// `--entry-cache-share`: Gluon's `Options::entry_cache_share` (slice
    /// 025); `None` for its default, 0 (off).
    entry_cache_share: Option<u8>,
    /// `--read-gap`: Gluon's `Options::read_gap_pages` (slice 044a).
    read_gap: Option<u8>,
    /// `--adaptive-io on|off`: Gluon's `Options::adaptive_io` (slice 046);
    /// `None` for its default (on).
    adaptive_io: Option<bool>,
    /// `--wire-frames on|off`: Gluon's `Options::wire_frames` (slice 054);
    /// `None` for its default (on).
    wire_frames: Option<bool>,
    /// `--lean-pages on|off`: Gluon's `Options::lean_pages` (slice 060);
    /// `None` for its default (on).
    lean_pages: Option<bool>,
    /// `--inline-value-max`: Gluon's `Options::inline_value_max` (`C`).
    inline_value_max: Option<u32>,
    /// `--old-inline-max`: Gluon's `Options::old_version_inline_max` (`O`).
    old_inline_max: Option<u32>,
    /// Slice OPT1 (design 06 §I.6): `--value-layout` with
    /// `--ilv-max-back`: Gluon's `Options::value_layout`.
    value_layout: Option<ValueLayout>,
    /// `--ilv-get-pages`: Gluon's `Options::interleave_get_pages`.
    ilv_get_pages: Option<u8>,
    /// `--codec`: Gluon's `compression.codec`.
    codec: Option<Codec>,
    /// `--bottommost-codec`: Gluon's `compression.bottommost_codec`.
    bottommost_codec: Option<Codec>,
    /// `--min-value-bytes`: Gluon's `compression.min_value_bytes`.
    min_value_bytes: Option<u32>,
    /// `--compression-threads`: Gluon's `compression.threads`.
    compression_threads: Option<u8>,
    /// `--decoder-contexts`: Gluon's `compression.decoder_contexts`.
    decoder_contexts: Option<u8>,
}

/// Slice OPT1: a `--flag` value that must fit a `u8` (the option's range
/// is checked at open, which names the field: nothing is wrapped).
fn flag_u8(a: &mut Args, flag: &str, field: &str) -> Result<Option<u8>, Failure> {
    a.num(flag)?
        .map(|v| u8::try_from(v).map_err(|_| format!("--{flag}: {v} is out of range for {field}")))
        .transpose()
}

/// Slice OPT1: `--codec` / `--bottommost-codec`.
fn flag_codec(a: &mut Args, flag: &str) -> Result<Option<Codec>, Failure> {
    match a.take(flag).as_deref() {
        None => Ok(None),
        Some("none") => Ok(Some(Codec::None)),
        Some("simdlz") => Ok(Some(Codec::Simdlz)),
        Some(v) => Err(format!("--{flag}: unknown codec {v:?} (none or simdlz)")),
    }
}

/// Slice OPT1 (design 06 §I.6): the interleaved layout's `max_back` when
/// `--ilv-max-back` is not given.
const ILV_MAX_BACK_DEFAULT: u8 = 4;

/// Slice OPT1: `--value-layout` and `--ilv-max-back` (design 06 §I.6).
/// `--ilv-max-back` is the interleaved layout's: refused with
/// `--value-layout runs`. Alone it keeps the default layout, which is
/// interleaved (slice FLIP1).
fn flag_layout(a: &mut Args) -> Result<Option<ValueLayout>, Failure> {
    let back = flag_u8(a, "ilv-max-back", "value_layout max_back (1..=16)")?;
    match (a.take("value-layout").as_deref(), back) {
        (None, None) => Ok(None),
        (Some("runs"), None) => Ok(Some(ValueLayout::Runs)),
        (Some("interleaved") | None, b) => Ok(Some(ValueLayout::Interleaved {
            max_back: b.unwrap_or(ILV_MAX_BACK_DEFAULT),
        })),
        (Some("runs"), Some(_)) => Err(
            "--ilv-max-back is the interleaved layout's: not with --value-layout runs".to_string(),
        ),
        (Some(v), _) => Err(format!(
            "--value-layout: unknown layout {v:?} (runs or interleaved)"
        )),
    }
}

/// Gluon's memory budget when `--memory-budget` is not given (slice 028):
/// the shares the options configure plus the minimums, so that any
/// configuration opens: memtables `memtable_bytes × (max_imms + 1)`, the
/// block cache, the background reserve, the decoder pool (slice CC, C7:
/// `budget::decoder_pool_bytes`, taken from the metadata share) and the
/// 16 MiB metadata floor; at least the 256 MiB minimum budget.
fn default_budget(o: &Options) -> u64 {
    let memtables = (o.memtable_bytes as u64).saturating_mul((o.max_imms as u64).saturating_add(1));
    memtables
        .saturating_add(o.block_cache_bytes)
        .saturating_add(budget::background_reserve(o))
        .saturating_add(budget::decoder_pool_bytes(o))
        .saturating_add(budget::MIN_METADATA_BYTES)
        .max(budget::MIN_MEMORY_BUDGET)
}

/// `--settle`: how a store is settled before it is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Settle {
    /// Gluon: flush. RocksDB: flush, then wait until nothing is pending.
    None,
    /// Gluon: flush, then `compact` (the triggers only). RocksDB: as
    /// `None`, its triggers having run by then.
    Levels,
    /// Gluon: flush, then `compact_all` (one level). RocksDB: flush,
    /// `compact_range` over every key, then wait.
    Compact,
}

impl Settle {
    /// The meta line's `settle` field.
    fn name(self) -> &'static str {
        match self {
            Settle::None => "none",
            Settle::Levels => "levels",
            Settle::Compact => "compact",
        }
    }
}

fn engine_sel(a: &mut Args) -> Result<EngineSel, Failure> {
    let rocksdb = match a.take("engine").as_deref() {
        None | Some("gluon") => false,
        Some("rocksdb") => true,
        Some(e) => return Err(format!("--engine: unknown engine {e:?}")),
    };
    let rocks_cache = match a.take("rocks-cache").as_deref() {
        None | Some("hyperclock") => "hyperclock",
        Some("lru") => "lru",
        Some(c) => {
            return Err(format!(
                "--rocks-cache: unknown cache {c:?} (lru or hyperclock)"
            ));
        }
    }
    .to_string();
    let sel = EngineSel {
        rocksdb,
        block_cache: a.num("block-cache")?.unwrap_or(8 << 20),
        uncached: a.take("uncached").is_some(),
        rocks_cache,
        rocks_default_readahead: a.take("rocks-default-readahead").is_some(),
        rocks_row_cache: a.num("rocks-row-cache")?.unwrap_or(0),
        rocks_jobs: a.num("rocks-jobs")?,
        memory_budget: a.num("memory-budget")?,
        key_page_share: a
            .num("key-page-share")?
            .map(|v| u8::try_from(v).map_err(|_| format!("--key-page-share: {v} above 255")))
            .transpose()?,
        meta_page_share: a
            .num("meta-page-share")?
            .map(|v| u8::try_from(v).map_err(|_| format!("--meta-page-share: {v} above 255")))
            .transpose()?,
        metadata_limit: a.num("metadata-limit")?,
        entry_cache_share: a
            .num("entry-cache-share")?
            .map(|v| u8::try_from(v).map_err(|_| format!("--entry-cache-share: {v} above 255")))
            .transpose()?,
        read_gap: a
            .num("read-gap")?
            .map(|v| u8::try_from(v).map_err(|_| format!("--read-gap: {v} above 255")))
            .transpose()?,
        adaptive_io: match a.take("adaptive-io").as_deref() {
            None => None,
            Some("on") => Some(true),
            Some("off") => Some(false),
            Some(v) => return Err(format!("--adaptive-io: {v:?} is not on or off")),
        },
        wire_frames: match a.take("wire-frames").as_deref() {
            None => None,
            Some("on") => Some(true),
            Some("off") => Some(false),
            Some(v) => return Err(format!("--wire-frames: {v:?} is not on or off")),
        },
        lean_pages: match a.take("lean-pages").as_deref() {
            None => None,
            Some("on") => Some(true),
            Some("off") => Some(false),
            Some(v) => return Err(format!("--lean-pages: {v:?} is not on or off")),
        },
        inline_value_max: a
            .num("inline-value-max")?
            .map(|v| u32::try_from(v).map_err(|_| format!("--inline-value-max: {v} too large")))
            .transpose()?,
        old_inline_max: a
            .num("old-inline-max")?
            .map(|v| u32::try_from(v).map_err(|_| format!("--old-inline-max: {v} too large")))
            .transpose()?,
        value_layout: flag_layout(a)?,
        ilv_get_pages: flag_u8(a, "ilv-get-pages", "interleave_get_pages (1..=64)")?,
        codec: flag_codec(a, "codec")?,
        bottommost_codec: flag_codec(a, "bottommost-codec")?,
        min_value_bytes: a
            .num("min-value-bytes")?
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    format!("--min-value-bytes: {v} is out of range for min_value_bytes")
                })
            })
            .transpose()?,
        compression_threads: flag_u8(a, "compression-threads", "compression.threads (1..=16)")?,
        decoder_contexts: flag_u8(a, "decoder-contexts", "decoder_contexts (1..=64)")?,
        settle: match a.take("settle").as_deref() {
            None | Some("none") => Settle::None,
            Some("levels") => Settle::Levels,
            Some("compact") => Settle::Compact,
            Some(v) => {
                return Err(format!(
                    "--settle: unknown mode {v:?} (none, levels or compact)"
                ));
            }
        },
    };
    if !sel.rocksdb
        && (sel.rocks_default_readahead || sel.rocks_jobs.is_some() || sel.rocks_row_cache > 0)
    {
        return Err("--rocks-* options need --engine rocksdb".to_string());
    }
    if sel.rocksdb && sel.key_page_share.is_some() {
        return Err("--key-page-share is Gluon's".to_string());
    }
    if sel.rocksdb && (sel.meta_page_share.is_some() || sel.metadata_limit.is_some()) {
        return Err("--meta-page-share and --metadata-limit are Gluon's".to_string());
    }
    if sel.rocksdb && sel.entry_cache_share.is_some() {
        return Err(
            "--entry-cache-share is Gluon's (RocksDB's row_cache is slice 028's)".to_string(),
        );
    }
    if sel.rocksdb && sel.adaptive_io.is_some() {
        return Err("--adaptive-io is Gluon's".to_string());
    }
    if sel.rocksdb && sel.wire_frames.is_some() {
        return Err("--wire-frames is Gluon's".to_string());
    }
    if sel.rocksdb && sel.lean_pages.is_some() {
        return Err("--lean-pages is Gluon's".to_string());
    }
    if sel.rocksdb
        && (sel.read_gap.is_some()
            || sel.inline_value_max.is_some()
            || sel.old_inline_max.is_some())
    {
        return Err("--read-gap, --inline-value-max and --old-inline-max are Gluon's".to_string());
    }
    if sel.rocksdb
        && (sel.value_layout.is_some()
            || sel.ilv_get_pages.is_some()
            || sel.codec.is_some()
            || sel.bottommost_codec.is_some()
            || sel.min_value_bytes.is_some()
            || sel.compression_threads.is_some()
            || sel.decoder_contexts.is_some())
    {
        return Err(
            "--value-layout, --ilv-max-back, --ilv-get-pages, --codec, --bottommost-codec, \
             --min-value-bytes, --compression-threads and --decoder-contexts are Gluon's"
                .to_string(),
        );
    }
    Ok(sel)
}

/// The LSM shape: tables and entries per level (index = level), as the
/// engine's current version has them. Trailing empty levels are cut.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Shape {
    files: Vec<u64>,
    entries: Vec<u64>,
}

impl Shape {
    fn from_levels(levels: impl IntoIterator<Item = (u64, u64)>) -> Shape {
        let mut s = Shape::default();
        for (f, e) in levels {
            s.files.push(f);
            s.entries.push(e);
        }
        while s.files.len() > 1 && s.files.last() == Some(&0) {
            s.files.pop();
            s.entries.pop();
        }
        if s.files.is_empty() {
            s.files.push(0);
            s.entries.push(0);
        }
        s
    }
}

/// Gluon's shape, read from the manifest in `db_dir` with
/// `manifest::recover` (every version change is a synced manifest edit, so
/// the manifest is the current version). Plain `StdFs`: not counted.
fn gluon_shape(db_dir: &Path) -> Shape {
    let fs: Arc<dyn gluon_storage::fs::Fs> = Arc::new(StdFs);
    match gluon_storage::manifest::recover(&fs, db_dir) {
        Ok(v) => Shape::from_levels(
            v.levels
                .iter()
                .map(|l| (l.len() as u64, l.iter().map(|t| t.entries).sum())),
        ),
        Err(e) => {
            eprintln!("shape: manifest recover: {e}");
            Shape::default()
        }
    }
}

/// What opening the store cost.
struct Opened {
    rss_before: Option<u64>,
    rss_after: Option<u64>,
    open_ns: u64,
    threads_after: Option<u64>,
}

/// Runs `f` while a sampler thread reads the process's thread count every
/// 20 ms; returns `f`'s result and the largest count seen, less the
/// sampler itself. RocksDB's background threads and the harness's reader
/// and writer threads are all in it.
fn sample_threads<T>(f: impl FnOnce() -> T) -> (T, Option<u64>) {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let stop = AtomicBool::new(false);
    let peak = AtomicU64::new(0);
    let out = std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                if let Some(n) = process::thread_count() {
                    peak.fetch_max(n, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        let out = f();
        stop.store(true, Ordering::Relaxed);
        out
    });
    let p = peak.load(Ordering::Relaxed);
    (out, (p > 0).then(|| p - 1))
}

/// CPU time over wall time: the cores the process kept busy.
fn cores(cpu_ns: u64, wall_ns: u64) -> Option<f64> {
    (wall_ns > 0).then(|| cpu_ns as f64 / wall_ns as f64)
}

/// [`open_store`], with the resident set sampled around it.
fn open_measured(dir: &Path, opts: Options, sel: &EngineSel) -> Result<(Store, Opened), Failure> {
    let rss_before = process::resident_bytes();
    let t = Instant::now();
    let store = open_store(dir, opts, sel)?;
    let open_ns = t.elapsed().as_nanos() as u64;
    let opened = Opened {
        rss_before,
        rss_after: process::resident_bytes(),
        open_ns,
        threads_after: process::thread_count(),
    };
    Ok((store, opened))
}

/// The variant name of the record's `engine` field.
fn variant_name(sel: &EngineSel) -> String {
    let mib = sel.block_cache >> 20;
    if sel.rocksdb {
        let ra = if sel.rocks_default_readahead {
            "-ra"
        } else {
            ""
        };
        let row = if sel.rocks_row_cache > 0 {
            format!("-row{}m", sel.rocks_row_cache >> 20)
        } else {
            String::new()
        };
        format!("rocksdb-{}-{mib}m-cache{row}{ra}", sel.rocks_cache)
    } else {
        // Slice 025: the entry cache's share of that cache, when on.
        match sel.entry_cache_share {
            Some(p) if p > 0 => format!("gluon-{mib}m-cache-ec{p}"),
            _ => format!("gluon-{mib}m-cache"),
        }
    }
}

/// The I/O alignment `StdFs::io_alignment` detects for the file system of
/// `dir`, the store's directory: `(offset, memory)`. Gluon's `--uncached`
/// reads use it; RocksDB's direct I/O sits on the same file system.
fn detected_alignment(dir: &Path) -> Option<(u64, u64)> {
    StdFs::io_alignment(dir)
        .ok()
        .map(|a| (a.offset as u64, a.memory as u64))
}

fn open_store(dir: &Path, mut opts: Options, sel: &EngineSel) -> Result<Store, Failure> {
    if sel.rocksdb {
        return open_rocks(dir, opts, sel);
    }
    opts.block_cache_bytes = sel.block_cache;
    // Slice OPT1 (design 06 §I.6): the layout and compression knobs, before
    // the default budget (the background reserve and the decoder pool
    // depend on them).
    if let Some(l) = sel.value_layout {
        opts.value_layout = l;
    }
    if let Some(n) = sel.ilv_get_pages {
        opts.interleave_get_pages = n;
    }
    if let Some(c) = sel.codec {
        opts.compression.codec = c;
    }
    if let Some(c) = sel.bottommost_codec {
        opts.compression.bottommost_codec = Some(c);
    }
    if let Some(n) = sel.min_value_bytes {
        opts.compression.min_value_bytes = n;
    }
    if let Some(n) = sel.compression_threads {
        opts.compression.threads = n;
    }
    if let Some(n) = sel.decoder_contexts {
        opts.compression.decoder_contexts = n;
    }
    opts.memory_budget = sel.memory_budget.unwrap_or_else(|| default_budget(&opts));
    if let Some(s) = sel.key_page_share {
        opts.key_page_share = s;
    }
    if let Some(s) = sel.meta_page_share {
        opts.meta_page_share = s;
    }
    if let Some(b) = sel.metadata_limit {
        opts.metadata_limit = Some(b);
    }
    if let Some(s) = sel.entry_cache_share {
        opts.entry_cache_share = s;
    }
    if let Some(g) = sel.read_gap {
        opts.read_gap_pages = g;
    }
    if let Some(on) = sel.adaptive_io {
        opts.adaptive_io = on;
    }
    if let Some(on) = sel.wire_frames {
        opts.wire_frames = on;
    }
    if let Some(on) = sel.lean_pages {
        opts.lean_pages = on;
    }
    if let Some(c) = sel.inline_value_max {
        opts.inline_value_max = c;
    }
    if let Some(o) = sel.old_inline_max {
        opts.old_version_inline_max = o;
    }
    let base = if sel.uncached {
        StdFs::uncached()
    } else {
        Arc::new(StdFs)
    };
    let io = CountingFs::new(base);
    let db_dir = dir.join("db");
    let db = Arc::new(
        Db::open(Arc::new(io.clone()), &db_dir, opts.clone())
            .map_err(|e| format!("open {}: {e}", dir.display()))?,
    );
    let flusher = Arc::clone(&db);
    let reporter = Arc::clone(&db);
    let handle = Arc::clone(&db);
    let settle = sel.settle;
    let shape_dir = db_dir.clone();
    let capacity = opts.block_cache_bytes;
    let settings = gluon_settings(&opts, sel);
    Ok(Store {
        engine: db,
        probe: Arc::new(io),
        name: variant_name(sel),
        flush: Box::new(move || {
            flusher.flush().map_err(|e| format!("flush: {e}"))?;
            match settle {
                Settle::None => {}
                Settle::Levels => flusher.compact().map_err(|e| format!("compact: {e}"))?,
                Settle::Compact => flusher
                    .compact_all()
                    .map_err(|e| format!("compact_all: {e}"))?,
            }
            Ok(())
        }),
        shape: Box::new(move || gluon_shape(&shape_dir)),
        cache: Box::new(move || gluon_cache_report(&reporter, capacity, &db_dir)),
        settings,
        io_mode: if sel.uncached { "uncached" } else { "buffered" },
        io_alignment: detected_alignment(dir),
        settle: sel.settle,
        gluon_db: Some(handle),
        gluon_opts: Some((
            background_name(opts.background).to_string(),
            opts.max_imms as u64,
            opts.l0_stop_trigger as u64,
        )),
    })
}

/// Slice OPT1: a codec's name in the meta line and its flags.
fn codec_name(c: Codec) -> &'static str {
    match c {
        Codec::None => "none",
        Codec::Simdlz => "simdlz",
    }
}

/// Gluon's settings for the meta line.
fn gluon_settings(o: &Options, sel: &EngineSel) -> Vec<(String, String)> {
    [
        ("memtable_bytes", o.memtable_bytes.to_string()),
        ("wal_segment_bytes", o.wal_segment_bytes.to_string()),
        ("block_bytes", o.block_bytes.to_string()),
        ("table_bytes", o.table_bytes.to_string()),
        ("l0_compaction_trigger", o.l0_compaction_trigger.to_string()),
        ("level_base_bytes", o.level_base_bytes.to_string()),
        ("level_multiplier", o.level_multiplier.to_string()),
        ("sync_writes", o.sync_writes.to_string()),
        ("block_cache_bytes", o.block_cache_bytes.to_string()),
        ("key_page_share", o.key_page_share.to_string()),
        ("meta_page_share", o.meta_page_share.to_string()),
        (
            "metadata_limit",
            o.metadata_limit
                .map_or_else(|| "none".to_string(), |b| b.to_string()),
        ),
        ("entry_cache_share", o.entry_cache_share.to_string()),
        (
            "entry_cache_max_entry_bytes",
            o.entry_cache_max_entry_bytes.to_string(),
        ),
        ("read_gap_pages", o.read_gap_pages.to_string()),
        ("adaptive_io", o.adaptive_io.to_string()),
        ("wire_frames", o.wire_frames.to_string()),
        ("lean_pages", o.lean_pages.to_string()),
        ("inline_value_max", o.inline_value_max.to_string()),
        (
            "old_version_inline_max",
            o.old_version_inline_max.to_string(),
        ),
        // Slice OPT1 (design 06 §I.6): every layout and compression knob,
        // under its `Options` field's path.
        (
            "value_layout",
            match o.value_layout {
                ValueLayout::Runs => "runs",
                ValueLayout::Interleaved { .. } => "interleaved",
            }
            .to_string(),
        ),
        (
            "ilv_max_back",
            match o.value_layout {
                ValueLayout::Runs => "none".to_string(),
                ValueLayout::Interleaved { max_back } => max_back.to_string(),
            },
        ),
        ("interleave_get_pages", o.interleave_get_pages.to_string()),
        (
            "compression.codec",
            codec_name(o.compression.codec).to_string(),
        ),
        (
            "compression.bottommost_codec",
            o.compression
                .bottommost_codec
                .map_or("unset", codec_name)
                .to_string(),
        ),
        (
            "compression.min_value_bytes",
            o.compression.min_value_bytes.to_string(),
        ),
        ("compression.threads", o.compression.threads.to_string()),
        (
            "compression.decoder_contexts",
            o.compression.decoder_contexts.to_string(),
        ),
        (
            "fs",
            if sel.uncached {
                "StdFs::uncached (F_NOCACHE on *.gtb)"
            } else {
                "StdFs (buffered)"
            }
            .to_string(),
        ),
        ("background_work", background_name(o.background).to_string()),
        ("max_imms", o.max_imms.to_string()),
        ("l0_stop_trigger", o.l0_stop_trigger.to_string()),
        ("memory_budget", o.memory_budget.to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

#[cfg(feature = "rocksdb")]
fn open_rocks(dir: &Path, opts: Options, sel: &EngineSel) -> Result<Store, Failure> {
    use gluon_bench::rocksdb_engine::{RocksConfig, RocksEngine};
    let cfg = RocksConfig {
        block_cache_bytes: to_usize(sel.block_cache, "--block-cache")?,
        cache_kind: sel.rocks_cache.parse()?,
        write_buffer_bytes: opts.memtable_bytes,
        max_background_jobs: sel
            .rocks_jobs
            .map(|j| i32::try_from(j).map_err(|_| "--rocks-jobs is too large".to_string()))
            .transpose()?,
        sync_writes: opts.sync_writes,
        direct_io: sel.uncached,
        default_readahead: sel.rocks_default_readahead,
        row_cache_bytes: to_usize(sel.rocks_row_cache, "--rocks-row-cache")?,
    };
    let e = Arc::new(
        RocksEngine::open(&dir.join("db"), &cfg)
            .map_err(|e| format!("open {}: {e}", dir.display()))?,
    );
    // Compactions of an earlier load must be done before anything is
    // measured.
    e.flush_and_settle().map_err(|e| format!("settle: {e}"))?;
    let flusher = Arc::clone(&e);
    let reporter = Arc::clone(&e);
    let shaper = Arc::clone(&e);
    let settle = sel.settle;
    let mut settings = Vec::new();
    for (section, keys) in ROCKS_SETTINGS {
        for key in *keys {
            let v = e
                .applied_option(section, key)
                .unwrap_or_else(|| "?".to_string());
            settings.push(((*key).to_string(), v));
        }
    }
    settings.push((
        "row_cache_bytes".to_string(),
        sel.rocks_row_cache.to_string(),
    ));
    settings.push((
        "block_cache_name".to_string(),
        e.cache_name().unwrap_or_else(|| "?".to_string()),
    ));
    settings.push((
        "block_cache_num_shard_bits".to_string(),
        e.cache_shard_bits()
            .map_or_else(|| "?".to_string(), |b| b.to_string()),
    ));
    Ok(Store {
        engine: Arc::clone(&e) as Arc<dyn Engine>,
        probe: e,
        name: variant_name(sel),
        flush: Box::new(move || {
            let t = Instant::now();
            // `levels` is `none`'s wait: RocksDB's triggers run in the
            // background, and the wait lets them finish.
            match settle {
                Settle::Compact => flusher.compact_and_settle(),
                Settle::None | Settle::Levels => flusher.flush_and_settle(),
            }
            .map_err(|e| format!("settle: {e}"))?;
            eprintln!("rocksdb settled in {:.1} s", t.elapsed().as_secs_f64());
            Ok(())
        }),
        shape: Box::new(move || match shaper.level_shape() {
            Ok(l) => Shape::from_levels(l),
            Err(e) => {
                eprintln!("shape: {e}");
                Shape::default()
            }
        }),
        cache: Box::new(move || reporter.cache_report()),
        settings,
        io_mode: if sel.uncached { "uncached" } else { "buffered" },
        io_alignment: detected_alignment(dir),
        settle: sel.settle,
        gluon_db: None,
        gluon_opts: None,
    })
}

/// The RocksDB options the meta line reads back from the `OPTIONS` file.
#[cfg(feature = "rocksdb")]
const ROCKS_SETTINGS: &[(&str, &[&str])] = &[
    (
        "DBOptions",
        &[
            "use_direct_reads",
            "use_direct_io_for_flush_and_compaction",
            "compaction_readahead_size",
            "max_background_jobs",
            "bytes_per_sync",
            "enable_pipelined_write",
        ],
    ),
    (
        "CFOptions \"default\"",
        &[
            "write_buffer_size",
            "max_write_buffer_number",
            "level0_file_num_compaction_trigger",
            "level_compaction_dynamic_level_bytes",
            "max_bytes_for_level_base",
            "max_bytes_for_level_multiplier",
            "target_file_size_base",
            "compression",
            "bottommost_compression",
        ],
    ),
    (
        "TableOptions/BlockBasedTable \"default\"",
        &[
            "block_size",
            "format_version",
            "filter_policy",
            "whole_key_filtering",
            "data_block_index_type",
            "cache_index_and_filter_blocks",
            "pin_l0_filter_and_index_blocks_in_cache",
            "max_auto_readahead_size",
        ],
    ),
];

#[cfg(not(feature = "rocksdb"))]
fn open_rocks(_: &Path, _: Options, sel: &EngineSel) -> Result<Store, Failure> {
    Err(format!(
        "--engine rocksdb needs a build with --features rocksdb (block cache {}, jobs {:?})",
        sel.block_cache, sel.rocks_jobs
    ))
}

// ---------------------------------------------------------------------------
// Output

struct Out {
    file: Option<fs::File>,
}

impl Out {
    fn new(path: Option<String>) -> Result<Out, Failure> {
        let file = path
            .map(|p| {
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                    .map_err(|e| format!("--out {p}: {e}"))
            })
            .transpose()?;
        Ok(Out { file })
    }

    fn json(&mut self, line: &str) -> Result<(), Failure> {
        match &mut self.file {
            Some(f) => writeln!(f, "{line}").map_err(|e| format!("--out: {e}")),
            None => {
                println!("{line}");
                Ok(())
            }
        }
    }
}

/// The line after every record: what [`RunRecord`] has no field for (and
/// the frozen tests do not let it grow). One per run.
#[derive(Serialize, Deserialize)]
struct MetaLine {
    kind: String,
    workload: String,
    /// `wall`: every ops/s in this file is ops over wall time.
    timing: String,
    /// A `--readers`/`--writers` run (otherwise `readers` is 1, `writers` 0).
    threaded: bool,
    readers: u64,
    writers: u64,
    read_ops_per_sec: f64,
    write_ops_per_sec: f64,
    /// 1, 5 and 15 minute load averages when the run ended.
    loadavg: Option<[f64; 3]>,
    /// Read ops inside `get` and `scan` over queries (the record's
    /// `reads_per_query` is the same number).
    query_reads_per_query: f64,
    query_read_ops: u64,
    /// Flush and compaction read ops of the run's puts.
    background_read_ops: u64,
    /// Share of the readers' window the writers were active in.
    writer_coverage: Option<f64>,
    reader_span_ns: Option<[u64; 2]>,
    /// Each reader's `[start_ns, end_ns]`, same clock as `reader_span_ns`.
    #[serde(default)]
    reader_spans_ns: Vec<[u64; 2]>,
    /// Each reader's op count.
    #[serde(default)]
    reader_ops_each: Vec<u64>,
    /// `Db::frame_stats()` after the timed run; null for RocksDB.
    #[serde(default)]
    frame_stats: Option<serde_json::Value>,
    /// The RAM disk helper's CPU over the timed run; null with none.
    #[serde(default)]
    helper: Option<serde_json::Value>,
    writer_span_ns: Option<[u64; 2]>,
    // Slice 013. Defaults keep older meta lines readable by `report`.
    /// The record's `engine` (the variant).
    #[serde(default)]
    engine: String,
    /// `uncached` or `buffered`.
    #[serde(default)]
    io_mode: String,
    /// Untimed warm-up ops before the timed pass.
    #[serde(default)]
    warmup_ops: u64,
    /// `ops` (a share of the workload's ops) or `scan` (one full user scan).
    #[serde(default)]
    warmup_kind: String,
    /// Pairs the warm-up scan returned (0 for an `ops` warm-up).
    #[serde(default)]
    warmup_scanned_entries: u64,
    /// Wall time of the warm-up.
    #[serde(default)]
    warmup_ns: u64,
    /// Process CPU time (user plus system) over the timed pass's wall
    /// time: the cores the process kept busy, background threads included.
    #[serde(default)]
    cpu_cores: Option<f64>,
    /// Process threads just after open, and the most seen during the timed
    /// pass (reader and writer threads and RocksDB's background threads
    /// included; the sampler itself excluded).
    #[serde(default)]
    threads_after_open: Option<u64>,
    #[serde(default)]
    threads_peak: Option<u64>,
    /// Resident set size just before and just after the store opened.
    #[serde(default)]
    rss_before_open: Option<u64>,
    #[serde(default)]
    rss_after_open: Option<u64>,
    /// Wall time of the open (for RocksDB, including its settle).
    #[serde(default)]
    open_ns: u64,
    /// Peak RSS and peak physical footprint at the end of the run.
    #[serde(default)]
    peak_rss_bytes: u64,
    #[serde(default)]
    peak_phys_footprint_bytes: Option<u64>,
    /// The cache's accounting after the warm-up and after the timed pass.
    #[serde(default)]
    cache_after_warmup: Option<CacheReport>,
    #[serde(default)]
    cache: Option<CacheReport>,
    /// Which `--settle` ran (`none`, `levels` or `compact`), and the LSM
    /// shape when the line was written.
    #[serde(default)]
    settle: String,
    #[serde(default)]
    l0_files: u64,
    #[serde(default)]
    l0_entries: u64,
    #[serde(default)]
    files_per_level: Vec<u64>,
    #[serde(default)]
    entries_per_level: Vec<u64>,
    /// The engine's settings (RocksDB: read back from its `OPTIONS` file).
    #[serde(default)]
    settings: Vec<(String, String)>,
    /// Gluon's `--gluon-background` (`inline` or `threads`), `--max-imms`
    /// and `--l0-stop-trigger`; empty and 0 for RocksDB and older lines.
    #[serde(default)]
    gluon_background: String,
    #[serde(default)]
    max_imms: u64,
    #[serde(default)]
    l0_stop_trigger: u64,
    /// The I/O alignment detected on the store directory's file system
    /// (`StdFs::io_alignment`, slice 021 review): file offsets and lengths
    /// of an uncached read are multiples of `io_align_offset`, its buffer
    /// address of `io_align_memory`. What Gluon's `--uncached` reads use,
    /// recorded for every run; `None` if detection failed, and on older
    /// lines.
    #[serde(default)]
    io_align_offset: Option<u64>,
    #[serde(default)]
    io_align_memory: Option<u64>,
    /// The process's `RLIMIT_NOFILE` soft limit before and after the
    /// harness raised it at startup (`gluon_sys::raise_nofile_limit`,
    /// slice 029), and the hard limit; `None` if unlimited or unknown, and
    /// on older lines.
    #[serde(default)]
    nofile_soft_before: Option<u64>,
    #[serde(default)]
    nofile_soft_after: Option<u64>,
    #[serde(default)]
    nofile_hard: Option<u64>,
    /// Gluon's I/O gate and controller (slice 046): `Db::io_stats` at the
    /// end of the warm-up and at the end of the run; `None` for RocksDB
    /// and older lines.
    #[serde(default)]
    io: Option<IoReport>,
    /// Gluon's table cache (slice 050, G): `Db::table_cache_stats` before
    /// and after the timed phase, and per-op rates over it; `None` for
    /// RocksDB and older lines.
    #[serde(default)]
    table_cache: Option<TableCacheReport>,
}

/// The meta line's `table_cache` object (slice 050).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TableCacheReport {
    before: TableCacheCounts,
    after: TableCacheCounts,
    /// Region reads (first Full loads and promotions) per op of the timed
    /// phase (`--ops`).
    full_loads_per_op: f64,
    /// Their bytes per op.
    region_bytes_per_op: f64,
    /// Index and filter pages shells read from files per op.
    meta_page_reads_per_op: f64,
}

/// `TableCacheStats`, field by field (it is `#[non_exhaustive]` and not
/// serializable).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct TableCacheCounts {
    max_open_files: u64,
    open: u64,
    opened: u64,
    evicted: u64,
    pinned: u64,
    full: u64,
    shells: u64,
    full_loads: u64,
    region_bytes: u64,
    shell_loads: u64,
    promotions: u64,
    demotions: u64,
    shell_evictions: u64,
    meta_page_reads: u64,
    meta_page_hits: u64,
}

impl TableCacheCounts {
    fn of(db: &Db) -> TableCacheCounts {
        let s = db.table_cache_stats();
        TableCacheCounts {
            max_open_files: s.max_open_files,
            open: s.open,
            opened: s.opened,
            evicted: s.evicted,
            pinned: s.pinned,
            full: s.full,
            shells: s.shells,
            full_loads: s.full_loads,
            region_bytes: s.region_bytes,
            shell_loads: s.shell_loads,
            promotions: s.promotions,
            demotions: s.demotions,
            shell_evictions: s.shell_evictions,
            meta_page_reads: s.meta_page_reads,
            meta_page_hits: s.meta_page_hits,
        }
    }
}

impl TableCacheReport {
    /// `before` and the store's counters now, over `ops` operations.
    fn new(before: TableCacheCounts, db: &Db, ops: u64) -> TableCacheReport {
        let after = TableCacheCounts::of(db);
        let per = |a: u64, b: u64| {
            if ops == 0 {
                0.0
            } else {
                a.saturating_sub(b) as f64 / ops as f64
            }
        };
        TableCacheReport {
            full_loads_per_op: per(after.full_loads, before.full_loads),
            region_bytes_per_op: per(after.region_bytes, before.region_bytes),
            meta_page_reads_per_op: per(after.meta_page_reads, before.meta_page_reads),
            before,
            after,
        }
    }
}

/// The meta line's `io` object (slice 046).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct IoReport {
    warmup: IoSnapshot,
    run: IoSnapshot,
}

/// One `Db::io_stats` reading. `T`, `B`, `g`, `P_c`, `Xmax` and `lmin`
/// are the values then; `waits_per_op` covers the phase (open to the end
/// of the warm-up, then the timed pass); `fg_in_flight_avg` and
/// `bg_in_flight_avg` are time-averaged from open.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct IoSnapshot {
    mode: String,
    target: u32,
    bg_cap: u32,
    gap: u8,
    compaction_read_pages: u32,
    t_bdp: f64,
    queue_allowance: u32,
    xmax_per_s: f64,
    handoff_ns: u64,
    lmin_ns: Vec<u64>,
    rounds: u64,
    gap_changes: u64,
    /// The `g` of each round in the controller's trace (its last 64
    /// rounds), distinct and sorted: the held `g` and the climb's probes
    /// (§15). Empty for older lines.
    #[serde(default)]
    gaps_in_trace: Vec<u8>,
    promotions: u64,
    fg_ops: u64,
    bg_ops: u64,
    ungated_ops: u64,
    fg_waits: u64,
    bg_waits: u64,
    waits_per_op: f64,
    fg_in_flight_avg: f64,
    bg_in_flight_avg: f64,
    fg_latency_p99_ns: u64,
    bg_latency_p99_ns: u64,
}

impl IoSnapshot {
    /// `s`, with waits per gated op since `since` (the start of the phase).
    fn new(s: &IoStats, since: Option<&IoStats>) -> IoSnapshot {
        let (w0, o0) = since.map_or((0, 0), |p| (p.fg.waits + p.bg.waits, p.fg.ops + p.bg.ops));
        let waits = (s.fg.waits + s.bg.waits).saturating_sub(w0);
        let ops = (s.fg.ops + s.bg.ops).saturating_sub(o0);
        IoSnapshot {
            mode: format!("{:?}", s.mode),
            target: s.target,
            bg_cap: s.bg_cap,
            gap: s.gap,
            compaction_read_pages: s.compaction_read_pages,
            t_bdp: finite(s.t_bdp),
            queue_allowance: s.queue_allowance,
            xmax_per_s: finite(s.xmax_per_s),
            handoff_ns: s.handoff_ns,
            lmin_ns: s.lmin_ns.to_vec(),
            rounds: s.rounds,
            gap_changes: s.gap_changes,
            gaps_in_trace: Vec::new(),
            promotions: s.promotions,
            fg_ops: s.fg.ops,
            bg_ops: s.bg.ops,
            ungated_ops: s.ungated.ops,
            fg_waits: s.fg.waits,
            bg_waits: s.bg.waits,
            waits_per_op: if ops == 0 {
                0.0
            } else {
                waits as f64 / ops as f64
            },
            fg_in_flight_avg: finite(s.fg.in_flight_avg),
            bg_in_flight_avg: finite(s.bg.in_flight_avg),
            fg_latency_p99_ns: s.fg.latency_p99_ns,
            bg_latency_p99_ns: s.bg.latency_p99_ns,
        }
    }
}

/// JSON has no non-finite numbers: they are written as 0.
fn finite(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

/// The `io` report columns: a header, then a row per phase.
fn format_io(io: &IoReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<8} {:>8} {:>5} {:>5} {:>3} {:>4} {:>9} {:>8} {:>8} {:>10}  g_in_trace",
        "io", "mode", "T", "B", "g", "P_c", "waits/op", "fg_infl", "bg_infl", "xmax/s"
    );
    for (phase, s) in [("warm-up", &io.warmup), ("run", &io.run)] {
        let _ = writeln!(
            out,
            "{:<8} {:>8} {:>5} {:>5} {:>3} {:>4} {:>9.4} {:>8.2} {:>8.2} {:>10.0}  {:?}",
            phase,
            s.mode,
            s.target,
            s.bg_cap,
            s.gap,
            s.compaction_read_pages,
            s.waits_per_op,
            s.fg_in_flight_avg,
            s.bg_in_flight_avg,
            s.xmax_per_s,
            s.gaps_in_trace,
        );
    }
    out
}

/// The distinct `g` of the controller's traced rounds, sorted (§15).
fn trace_gaps(db: &Db) -> Vec<u8> {
    let mut g: Vec<u8> = db.io_trace().iter().map(|r| r.gap).collect();
    g.sort_unstable();
    g.dedup();
    g
}

/// The run's stderr line (slice 046 §7).
fn io_line(s: &IoStats) -> String {
    format!(
        "adaptive-io: T={} B={} g={} Pc={} xmax={:.0} lmin={:?}",
        s.target, s.bg_cap, s.gap, s.compaction_read_pages, s.xmax_per_s, s.lmin_ns
    )
}

/// The `RLIMIT_NOFILE` limits around the startup raise (slice 029).
#[derive(Debug, Clone, Copy, Default)]
struct Nofile {
    before: Option<u64>,
    after: Option<u64>,
    hard: Option<u64>,
}

static NOFILE: std::sync::OnceLock<Nofile> = std::sync::OnceLock::new();

/// Raises the `RLIMIT_NOFILE` soft limit to the hard limit (capped on
/// macOS by `kern.maxfilesperproc`) and prints the limits on one line,
/// `nofile: soft A -> B (hard H)`, for the meta lines too (slice 029).
/// The engine never changes the limit itself; a harness that opens
/// thousands of tables does.
fn raise_nofile() {
    let show = |v: Option<u64>| v.map_or_else(|| "unlimited".to_string(), |n| n.to_string());
    let before = gluon_sys::nofile_limits().ok();
    let raised = gluon_sys::raise_nofile_limit();
    let after = gluon_sys::nofile_limits().ok();
    let n = Nofile {
        before: before.and_then(|l| l.soft),
        after: after.and_then(|l| l.soft),
        hard: after.and_then(|l| l.hard),
    };
    match raised {
        Ok(_) => eprintln!(
            "nofile: soft {} -> {} (hard {})",
            show(n.before),
            show(n.after),
            show(n.hard)
        ),
        Err(e) => eprintln!(
            "nofile: soft {} -> {} (hard {}); raise failed: {e}",
            show(n.before),
            show(n.after),
            show(n.hard)
        ),
    }
    let _ = NOFILE.set(n);
}

impl MetaLine {
    fn new(workload: Workload, threaded: bool) -> MetaLine {
        MetaLine {
            kind: "meta".to_string(),
            workload: workload.to_string(),
            timing: "wall".to_string(),
            threaded,
            readers: 1,
            writers: 0,
            read_ops_per_sec: 0.0,
            write_ops_per_sec: 0.0,
            loadavg: process::load_average(),
            query_reads_per_query: 0.0,
            query_read_ops: 0,
            background_read_ops: 0,
            writer_coverage: None,
            reader_span_ns: None,
            reader_spans_ns: Vec::new(),
            reader_ops_each: Vec::new(),
            frame_stats: None,
            helper: None,
            writer_span_ns: None,
            engine: String::new(),
            io_mode: String::new(),
            warmup_ops: 0,
            warmup_kind: String::new(),
            warmup_scanned_entries: 0,
            warmup_ns: 0,
            cpu_cores: None,
            threads_after_open: None,
            threads_peak: None,
            rss_before_open: None,
            rss_after_open: None,
            open_ns: 0,
            peak_rss_bytes: 0,
            peak_phys_footprint_bytes: None,
            cache_after_warmup: None,
            cache: None,
            settle: "none".to_string(),
            l0_files: 0,
            l0_entries: 0,
            files_per_level: Vec::new(),
            entries_per_level: Vec::new(),
            settings: Vec::new(),
            gluon_background: String::new(),
            max_imms: 0,
            l0_stop_trigger: 0,
            io_align_offset: None,
            io_align_memory: None,
            nofile_soft_before: NOFILE.get().and_then(|n| n.before),
            nofile_soft_after: NOFILE.get().and_then(|n| n.after),
            nofile_hard: NOFILE.get().and_then(|n| n.hard),
            io: None,
            table_cache: None,
        }
    }

    /// Fills in what the store and process know at the end of a run.
    fn with_store(mut self, store: &Store, opened: &Opened) -> MetaLine {
        self.engine.clone_from(&store.name);
        self.io_mode = store.io_mode.to_string();
        self.io_align_offset = store.io_alignment.map(|a| a.0);
        self.io_align_memory = store.io_alignment.map(|a| a.1);
        self.rss_before_open = opened.rss_before;
        self.rss_after_open = opened.rss_after;
        self.open_ns = opened.open_ns;
        self.threads_after_open = opened.threads_after;
        self.peak_rss_bytes = process::peak_rss_bytes();
        self.peak_phys_footprint_bytes = process::peak_phys_footprint_bytes();
        self.cache = Some((store.cache)());
        self.settings.clone_from(&store.settings);
        if let Some((b, m, l)) = &store.gluon_opts {
            self.gluon_background.clone_from(b);
            self.max_imms = *m;
            self.l0_stop_trigger = *l;
        }
        let shape = (store.shape)();
        self.l0_files = shape.files.first().copied().unwrap_or(0);
        self.l0_entries = shape.entries.first().copied().unwrap_or(0);
        self.files_per_level = shape.files;
        self.entries_per_level = shape.entries;
        self.settle = store.settle.name().to_string();
        self
    }

    fn json(&self) -> Result<String, Failure> {
        serde_json::to_string(self).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Commands

fn dataset(a: &mut Args, meta: Option<&Meta>) -> Result<WorkloadSpec, Failure> {
    let key_count = a
        .num("keys")?
        .or(meta.map(|m| m.key_count))
        .unwrap_or(1_000_000);
    let key_size = a
        .num("key-size")?
        .or(meta.map(|m| m.key_size))
        .unwrap_or(16);
    if key_size < 8 {
        // Keys are an 8-byte index; a shorter key wraps and repeats.
        return Err(format!("--key-size must be at least 8, got {key_size}"));
    }
    let value_size = a
        .num("value-size")?
        .or(meta.map(|m| m.value_size))
        .unwrap_or(100);
    let seed = a.num("seed")?.or(meta.map(|m| m.seed)).unwrap_or(1);
    Ok(WorkloadSpec {
        key_count,
        key_size: to_usize(key_size, "--key-size")?,
        value_size: to_usize(value_size, "--value-size")?,
        op_count: 0,
        distribution: Distribution::Uniform,
        scan_len: 100,
        seed,
    })
}

fn require_dir(a: &mut Args) -> Result<PathBuf, Failure> {
    a.take("dir")
        .map(PathBuf::from)
        .ok_or_else(|| "--dir is required".to_string())
}

fn cmd_load(mut a: Args) -> Result<(), Failure> {
    let dir = require_dir(&mut a)?;
    let spec = dataset(&mut a, None)?;
    let order = match a.take("order").as_deref() {
        None | Some("sequential") => LoadOrder::Sequential,
        Some("random") => LoadOrder::Random,
        Some(o) => return Err(format!("--order: unknown order {o:?}")),
    };
    let opts = engine_options(&mut a)?;
    let sel = engine_sel(&mut a)?;
    let mut out = Out::new(a.take("out"))?;
    a.finish()?;

    if dir.join("db").exists() {
        return Err(format!(
            "{}/db exists; load needs a fresh directory",
            dir.display()
        ));
    }
    fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let (store, opened) = open_measured(&dir, opts, &sel)?;
    let (db, io) = (&*store.engine, &*store.probe);
    let spec = WorkloadSpec {
        op_count: spec.key_count,
        ..spec
    };
    let mut report =
        run_engine(db, load_ops(&spec, order), io).map_err(|e| format!("load: {e}"))?;
    // The flush that makes the load durable in tables is part of the load.
    let (t, cpu, io0) = (Instant::now(), process::cpu_time_ns(), io.counts());
    (store.flush)()?;
    report.elapsed_ns += t.elapsed().as_nanos() as u64;
    report.cpu_ns += process::cpu_time_ns().saturating_sub(cpu);
    let io1 = io.counts();
    report.io.read_ops += io1.read_ops - io0.read_ops;
    report.io.read_bytes += io1.read_bytes - io0.read_bytes;
    report.io.write_ops += io1.write_ops - io0.write_ops;
    report.io.write_bytes += io1.write_bytes - io0.write_bytes;
    report.io.syncs += io1.syncs - io0.syncs;
    report.io.dir_syncs += io1.dir_syncs - io0.dir_syncs;

    let meta = Meta {
        key_count: spec.key_count,
        key_size: spec.key_size as u64,
        value_size: spec.value_size as u64,
        seed: spec.seed,
    };
    fs::write(
        meta_path(&dir),
        serde_json::to_vec(&meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write meta: {e}"))?;

    let mut rec = RunRecord::new(Workload::FillRandom, &spec, &report);
    rec.engine.clone_from(&store.name);
    rec.workload = match order {
        LoadOrder::Sequential => "load-sequential",
        LoadOrder::Random => "load-random",
    }
    .to_string();
    rec.io_mode = store.io_mode.to_string();
    rec.dir = dir.display().to_string();
    rec.reads_per_query = report.query_reads_per_query();
    out.json(&rec.to_json_line())?;
    let mut meta = MetaLine::new(Workload::FillRandom, false).with_store(&store, &opened);
    meta.workload = rec.workload.clone();
    meta.write_ops_per_sec = rec.ops_per_sec;
    meta.background_read_ops = report.background_read_ops();
    out.json(&meta.json()?)?;
    print!("{}", format_table(&[rec]));
    store.close()
}

fn cmd_run(mut a: Args) -> Result<(), Failure> {
    let workload: Workload = a
        .positional
        .first()
        .ok_or("run needs a workload")?
        .parse()?;
    let dir = require_dir(&mut a)?;
    let meta = read_meta(&dir);
    let mut spec = dataset(&mut a, meta.as_ref())?;
    spec.op_count = a.num("ops")?.unwrap_or(1_000_000);
    spec.scan_len = to_usize(a.num("scan-len")?.unwrap_or(100), "--scan-len")?;
    let theta = a.float("theta")?.unwrap_or(0.99);
    spec.distribution = match a.take("dist").as_deref() {
        None | Some("zipf") => Distribution::Zipf { theta },
        Some("uniform") => Distribution::Uniform,
        Some(d) => return Err(format!("--dist: unknown distribution {d:?}")),
    };
    let write_ops = a.num("write-ops")?;
    let readers = a.num("readers")?;
    let writers = a.num("writers")?;
    let warmup_scan = a.take("warmup-scan").is_some();
    let warmup_pct = a.num("warmup-pct")?.unwrap_or(DEFAULT_WARMUP_PCT);
    if warmup_pct > 100 {
        return Err(format!(
            "--warmup-pct must be at most 100, got {warmup_pct}"
        ));
    }
    let cache_trace = a.take("cache-trace").map(PathBuf::from);
    let opts = engine_options(&mut a)?;
    let sel = engine_sel(&mut a)?;
    let mut out = Out::new(a.take("out"))?;
    a.finish()?;

    let (store, opened) = open_measured(&dir, opts, &sel)?;
    if sel.settle != Settle::None {
        (store.flush)()?;
    }
    let traced = match &cache_trace {
        None => None,
        Some(_) => Some(
            store
                .gluon_db
                .as_deref()
                .and_then(Db::page_cache)
                .ok_or("--cache-trace needs Gluon with a block cache")?,
        ),
    };
    if let Some(c) = traced {
        c.trace_start();
    }
    let (db, io) = (&*store.engine, &*store.probe);
    let dir_str = dir.display().to_string();
    let threaded = readers.is_some() || writers.is_some();
    let warm_writes = !threaded || writers.unwrap_or(0) > 0;
    let t_warm = Instant::now();
    let (warmup_ops, warmup_scanned) = if warmup_scan {
        (0, warmup_full_scan(db, io)?)
    } else {
        (warmup(db, io, workload, &spec, warmup_pct, warm_writes)?, 0)
    };
    let warmup_ns = t_warm.elapsed().as_nanos() as u64;
    if let Some(c) = traced {
        c.trace_mark();
    }
    let cache_after_warmup = Some((store.cache)());
    // Slice 050: the table cache before the timed phase.
    let tc_before = store.gluon_db.as_deref().map(TableCacheCounts::of);
    let table_cache = |db: Option<&Arc<Db>>| -> Option<TableCacheReport> {
        Some(TableCacheReport::new(tc_before?, db?, spec.op_count))
    };
    let io_warm = store
        .gluon_db
        .as_ref()
        .map(|d| (d.io_stats(), trace_gaps(d)));
    // Slice 046: the `io` object and the stderr line, at the end of the run.
    let io_report = |db: Option<&Arc<Db>>| -> Option<IoReport> {
        let (db, (warm, warm_gaps)) = (db?, io_warm.as_ref()?);
        let end = db.io_stats();
        let end_gaps = trace_gaps(db);
        eprintln!("{} gaps_in_trace={end_gaps:?}", io_line(&end));
        let mut warmup = IoSnapshot::new(warm, None);
        warmup.gaps_in_trace.clone_from(warm_gaps);
        let mut run = IoSnapshot::new(&end, Some(warm));
        run.gaps_in_trace = end_gaps;
        Some(IoReport { warmup, run })
    };
    let warm_meta = |m: &mut MetaLine| {
        m.warmup_ops = warmup_ops;
        m.warmup_kind = if warmup_scan { "scan" } else { "ops" }.to_string();
        m.warmup_scanned_entries = warmup_scanned;
        m.warmup_ns = warmup_ns;
    };

    if !threaded {
        let (t, cpu0) = (Instant::now(), process::cpu_time_ns());
        let (report, threads_peak) =
            sample_threads(|| run_engine(db, generate(workload, &spec), io));
        let report = report.map_err(|e| format!("run: {e}"))?;
        // Wall time here includes the op generator, as the CPU time does.
        let run_cores = cores(
            process::cpu_time_ns().saturating_sub(cpu0),
            t.elapsed().as_nanos() as u64,
        );
        let mut rec = RunRecord::new(workload, &spec, &report);
        rec.engine.clone_from(&store.name);
        rec.io_mode = store.io_mode.to_string();
        rec.dir = dir_str;
        // Queries only: flush and compaction reads are in `read_ops` but
        // not here (they are in the meta line).
        rec.reads_per_query = report.query_reads_per_query();
        out.json(&rec.to_json_line())?;
        let mut meta = MetaLine::new(workload, false).with_store(&store, &opened);
        warm_meta(&mut meta);
        meta.cache_after_warmup = cache_after_warmup;
        meta.read_ops_per_sec = rec.ops_per_sec;
        meta.cpu_cores = run_cores;
        meta.threads_peak = threads_peak;
        meta.query_reads_per_query = report.query_reads_per_query();
        meta.query_read_ops = report.query_read_ops;
        meta.background_read_ops = report.background_read_ops();
        meta.io = io_report(store.gluon_db.as_ref());
        meta.table_cache = table_cache(store.gluon_db.as_ref());
        out.json(&meta.json()?)?;
        print!("{}", format_table(&[rec]));
        if let Some(io) = &meta.io {
            print!("{}", format_io(io));
        }
        if let (Some(path), Some(c)) = (&cache_trace, traced) {
            let queries = report.counts.reads + report.counts.scans;
            write_cache_trace(
                path,
                c,
                &trace_head(workload, &spec, queries, report.query_read_ops, 1),
            )?;
        }
        return store.close();
    }

    let threads = Threads {
        readers: to_usize(readers.unwrap_or(1), "--readers")?,
        writers: to_usize(writers.unwrap_or(0), "--writers")?,
    };
    let (reads, mut writes) = split_ops(generate(workload, &spec));
    if threads.writers == 0 {
        writes.clear();
    } else if writes.is_empty() {
        // A read-only workload gets a writer with its own seed, and by
        // default 5% as many writes as there are ops (the YCSB B/E ratio).
        let n = write_ops.unwrap_or(spec.op_count / 20);
        writes = writer_stream(&spec, n);
    }
    if let Some(n) = write_ops {
        writes.truncate(to_usize(n, "--write-ops")?);
    }
    let helper_window = helper::HelperWindow::start(&dir);
    let (t, cpu0) = (Instant::now(), process::cpu_time_ns());
    let (result, threads_peak) =
        sample_threads(|| run_threaded_engine_detailed(db, reads, writes, threads, io));
    let (r, detail) = result.map_err(|e| format!("run: {e}"))?;
    let cpu_ns = process::cpu_time_ns().saturating_sub(cpu0);
    let wall_ns = t.elapsed().as_nanos() as u64;
    let run_cores = cores(cpu_ns, wall_ns);
    let helper_json = helper_window.map(|w| w.finish(wall_ns, detail.query_read_ops));

    let mut rec = threaded_record(workload, &spec, &r, cpu_ns, dir_str);
    rec.engine.clone_from(&store.name);
    rec.io_mode = store.io_mode.to_string();
    let queries = r.read_counts.reads + r.read_counts.scans + r.write_counts.reads;
    let qrpq = if queries == 0 {
        0.0
    } else {
        detail.query_read_ops as f64 / queries as f64
    };
    rec.reads_per_query = qrpq;
    out.json(&rec.to_json_line())?;
    let mut meta = MetaLine::new(workload, true).with_store(&store, &opened);
    warm_meta(&mut meta);
    meta.cache_after_warmup = cache_after_warmup;
    meta.readers = r.readers as u64;
    meta.writers = r.writers as u64;
    meta.read_ops_per_sec = r.read_ops_per_sec;
    meta.write_ops_per_sec = r.write_ops_per_sec;
    meta.cpu_cores = run_cores;
    meta.threads_peak = threads_peak;
    meta.query_reads_per_query = qrpq;
    meta.query_read_ops = detail.query_read_ops;
    meta.background_read_ops = r.io.read_ops.saturating_sub(detail.query_read_ops);
    meta.writer_coverage = detail.writer_coverage();
    let span = |s: &[Span]| {
        let live: Vec<_> = s.iter().filter(|s| s.end_ns > s.start_ns).collect();
        Some([
            live.iter().map(|s| s.start_ns).min()?,
            live.iter().map(|s| s.end_ns).max()?,
        ])
    };
    meta.reader_span_ns = span(&detail.reader_spans);
    meta.writer_span_ns = span(&detail.writer_spans);
    meta.reader_spans_ns = detail
        .reader_spans
        .iter()
        .map(|s| [s.start_ns, s.end_ns])
        .collect();
    meta.reader_ops_each = r.reader_ops.clone();
    meta.frame_stats = store.gluon_db.as_ref().map(|d| {
        let f = d.frame_stats();
        serde_json::json!({
            "wired": f.wired,
            "arena_frames": f.arena_frames,
            "wired_bytes": f.wired_bytes,
            "fallbacks": f.fallbacks,
            "slabs": f.slabs,
            "frames_out": f.frames_out,
            "staged": f.staged,
            "staging_full": f.staging_full,
        })
    });
    meta.helper = helper_json;
    meta.io = io_report(store.gluon_db.as_ref());
    meta.table_cache = table_cache(store.gluon_db.as_ref());
    out.json(&meta.json()?)?;
    print!("{}", format_table(&[rec]));
    if let Some(io) = &meta.io {
        print!("{}", format_io(io));
    }
    if let (Some(path), Some(c)) = (&cache_trace, traced) {
        let head = trace_head(
            workload,
            &spec,
            queries,
            detail.query_read_ops,
            r.readers as u64,
        );
        write_cache_trace(path, c, &head)?;
    }
    store.close()
}

/// `--cache-trace`'s `FILE.json`: what the run measured, for the replay to
/// check its misses against.
#[derive(Serialize)]
struct TraceHead {
    workload: String,
    ops: u64,
    /// Reads and scans: the queries `query_read_ops` is spread over.
    queries: u64,
    /// Reads the queries made (the `CountingFs` thread tally).
    query_read_ops: u64,
    readers: u64,
    key_count: u64,
    seed: u64,
    /// Filled in by `write_cache_trace`.
    capacity: u64,
    shards: u64,
    shard_capacity: u64,
    page_charge: u64,
    entry_overhead: u64,
    events: u64,
}

fn trace_head(
    workload: Workload,
    spec: &WorkloadSpec,
    queries: u64,
    query_read_ops: u64,
    readers: u64,
) -> TraceHead {
    TraceHead {
        workload: workload.to_string(),
        ops: spec.op_count,
        queries,
        query_read_ops,
        readers,
        key_count: spec.key_count,
        seed: spec.seed,
        capacity: 0,
        shards: 0,
        shard_capacity: 0,
        page_charge: gluon_storage::cache::PAGE_CHARGE,
        entry_overhead: gluon_storage::cache::ENTRY_OVERHEAD,
        events: 0,
    }
}

/// Writes the events `cache` recorded to `path` (24 bytes each, little
/// endian: file u64, index u64, shard u16, kind u8, priority u8, outcome
/// u8, admitted-as u8, 2 zero bytes; codes in `cache_replay`) and `head`
/// to `path.json`.
fn write_cache_trace(
    path: &Path,
    cache: &gluon_storage::cache::Pages,
    head: &TraceHead,
) -> Result<(), Failure> {
    use gluon_storage::cache::{InsertOutcome, Priority, TraceKind};
    let prio = |p: Priority| match p {
        Priority::Protected => 0u8,
        Priority::Normal => 1,
        Priority::Low => 2,
        Priority::Meta => 3,
    };
    let events = cache.trace_take();
    let mut buf = Vec::with_capacity(events.len() * 24);
    for e in &events {
        let (kind, p, outcome, admitted) = match e.kind {
            TraceKind::Hit => (0u8, 0u8, 0u8, 0u8),
            TraceKind::Miss => (1, 0, 0, 0),
            TraceKind::Insert(p, o) => {
                let (o, a) = match o {
                    InsertOutcome::Admitted(a) => (0, prio(a)),
                    InsertOutcome::Held => (1, 0),
                    InsertOutcome::Bypassed => (2, 0),
                    InsertOutcome::TooLarge => (3, 0),
                };
                (2, prio(p), o, a)
            }
            TraceKind::EraseFile => (3, 0, 0, 0),
            TraceKind::Mark => (4, 0, 0, 0),
        };
        buf.extend_from_slice(&e.file.to_le_bytes());
        buf.extend_from_slice(&e.index.to_le_bytes());
        buf.extend_from_slice(&e.shard.to_le_bytes());
        buf.extend_from_slice(&[kind, p, outcome, admitted, 0, 0]);
    }
    fs::write(path, &buf).map_err(|e| format!("write {}: {e}", path.display()))?;
    let head = TraceHead {
        workload: head.workload.clone(),
        capacity: cache.capacity(),
        shards: cache.shards() as u64,
        shard_capacity: cache.shard_capacity(),
        events: events.len() as u64,
        ..*head
    };
    let json = serde_json::to_vec(&head).map_err(|e| e.to_string())?;
    let mut jpath = path.as_os_str().to_owned();
    jpath.push(".json");
    fs::write(&jpath, json).map_err(|e| format!("write trace head: {e}"))?;
    eprintln!("cache-trace: {} events to {}", events.len(), path.display());
    Ok(())
}

/// The warm-up's share of `--ops` by default (slice 013: 10%, the same
/// for every engine).
const DEFAULT_WARMUP_PCT: u64 = 10;

/// Added to the spec's seed for the warm-up's ops, so the timed pass does
/// not replay them ("WARM").
const WARMUP_SEED_SALT: u64 = 0x5741_524D;

/// The untimed scan warm-up (maintainer ruling for slice 013): one full
/// user scan of the key space (`ScanAll`, paged by the runner), which fills
/// each engine's block cache as far as its capacity and policy allow
/// (Gluon: user scans fill the cache; RocksDB: `fill_cache`, on by
/// default). Returns the pairs scanned.
fn warmup_full_scan(db: &dyn Engine, io: &dyn IoProbe) -> Result<u64, Failure> {
    let report = run_engine(db, [Op::ScanAll], io).map_err(|e| format!("warm-up scan: {e}"))?;
    Ok(report.counts.scanned_entries)
}

/// The untimed warm-up: the first `pct`% of `spec.op_count` ops of
/// `workload` drawn with the seed plus [`WARMUP_SEED_SALT`], on this thread.
/// The spec is otherwise the run's, so the key chooser (and Zipf's hot
/// set) is the same. With `writes` false only the reads are run, so a
/// read-only threaded run stays read-only. Returns the ops run.
fn warmup(
    db: &dyn Engine,
    io: &dyn IoProbe,
    workload: Workload,
    spec: &WorkloadSpec,
    pct: u64,
    writes: bool,
) -> Result<u64, Failure> {
    let n = spec.op_count.saturating_mul(pct) / 100;
    if n == 0 {
        return Ok(0);
    }
    let warm = WorkloadSpec {
        seed: spec.seed.wrapping_add(WARMUP_SEED_SALT),
        ..spec.clone()
    };
    let n = usize::try_from(n).map_err(|_| "--warmup-pct: too many ops".to_string())?;
    let ops = generate(workload, &warm).take(n);
    let report = if writes {
        run_engine(db, ops, io)
    } else {
        let (reads, _) = split_ops(ops);
        run_engine(db, reads, io)
    }
    .map_err(|e| format!("warm-up: {e}"))?;
    Ok(report.counts.ops)
}

/// The threaded run as one record: all ops, the readers' latencies, and
/// `threads` = readers + writers. `ops_per_sec` counts reads and writes.
fn threaded_record(
    workload: Workload,
    spec: &WorkloadSpec,
    r: &ThreadedReport,
    cpu_ns: u64,
    dir: String,
) -> RunRecord {
    let (rc, wc) = (&r.read_counts, &r.write_counts);
    let counts = OpCounts {
        ops: rc.ops + wc.ops,
        reads: rc.reads + wc.reads,
        read_hits: rc.read_hits + wc.read_hits,
        writes: rc.writes + wc.writes,
        scans: rc.scans + wc.scans,
        scanned_entries: rc.scanned_entries + wc.scanned_entries,
    };
    let queries = counts.reads + counts.scans;
    let report = RunReport {
        counts,
        io: r.io,
        reads_per_query: if queries == 0 {
            0.0
        } else {
            r.io.read_ops as f64 / queries as f64
        },
        query_read_ops: 0,
        query_read_bytes: 0,
        latency: r.read_latency,
        elapsed_ns: r.elapsed_ns,
        cpu_ns,
    };
    let mut rec = RunRecord::new(workload, spec, &report);
    rec.threads = (r.readers + r.writers) as u64;
    rec.dir = dir;
    rec
}

fn cmd_report(a: Args) -> Result<(), Failure> {
    let mut text = String::new();
    if a.positional.is_empty() {
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| format!("stdin: {e}"))?;
    }
    for f in &a.positional {
        text.push_str(&fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?);
        text.push('\n');
    }
    a.finish()?;
    let mut records = Vec::new();
    let mut scaling: Vec<MetaLine> = Vec::new();
    let mut ios: Vec<(String, String, IoReport)> = Vec::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        if let Ok(r) = RunRecord::from_json_line(line) {
            records.push(r);
        } else if let Ok(s) = serde_json::from_str::<MetaLine>(line) {
            if let Some(io) = &s.io {
                ios.push((s.engine.clone(), s.workload.clone(), io.clone()));
            }
            if s.threaded {
                scaling.push(s);
            }
        } else {
            return Err(format!("line {}: not a gluon-bench record", n + 1));
        }
    }
    print!("{}", format_table(&records));
    for (engine, workload, io) in &ios {
        println!("\n{engine} {workload}");
        print!("{}", format_io(io));
    }
    let mut workloads: Vec<&str> = Vec::new();
    for s in &scaling {
        if !workloads.contains(&s.workload.as_str()) {
            workloads.push(&s.workload);
        }
    }
    for w in workloads {
        let reports: Vec<ThreadedReport> = scaling
            .iter()
            .filter(|s| s.workload == w)
            .map(|s| ThreadedReport {
                readers: s.readers as usize,
                writers: s.writers as usize,
                reader_ops: Vec::new(),
                writer_ops: Vec::new(),
                read_counts: OpCounts::default(),
                write_counts: OpCounts::default(),
                io: Default::default(),
                elapsed_ns: 1,
                read_ops_per_sec: s.read_ops_per_sec,
                write_ops_per_sec: s.write_ops_per_sec,
                read_latency: LatencySummary::default(),
            })
            .collect();
        println!("\nreader scaling: {w}");
        print!("{}", format_scaling(&scaling_rows(&reports)));
    }
    Ok(())
}

fn cmd_profile_fold(a: Args) -> Result<(), Failure> {
    let file = a.positional.first().ok_or("profile-fold needs a file")?;
    let text = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    print!("{}", fold_sample_output(&text)?);
    Ok(())
}

fn cmd_profile_report(mut a: Args) -> Result<(), Failure> {
    let file = a
        .positional
        .first()
        .ok_or("profile-report needs a folded-stacks file")?
        .clone();
    let ops = a.num("ops")?.ok_or("--ops is required")?;
    let interval_ns = a.num("interval-ns")?.unwrap_or(1_000_000);
    let top = to_usize(a.num("top")?.unwrap_or(5), "--top")?;
    a.finish()?;
    let text = fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
    let frames = top_self_frames(&text, top)?;
    let lw = lock_wait(&text, interval_ns, ops)?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "top {top} frames by self time ({} samples):",
        lw.total_samples
    );
    for f in &frames {
        let _ = writeln!(
            s,
            "  {:>6.2}%  {:>8}  {}",
            f.self_fraction * 100.0,
            f.self_samples,
            f.frame
        );
    }
    let _ = writeln!(
        s,
        "lock wait per op ({ops} ops, {interval_ns} ns per sample): mutex {:.1} ns ({} samples), rwlock {:.1} ns ({} samples)",
        lw.mutex_ns_per_op, lw.mutex_samples, lw.rwlock_ns_per_op, lw.rwlock_samples
    );
    print!("{s}");
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let result = (|| -> Result<(), Failure> {
        let Some(cmd) = argv.first() else {
            print!("{USAGE}");
            return Err("no command".to_string());
        };
        if matches!(cmd.as_str(), "--help" | "-h" | "help") {
            print!("{USAGE}");
            return Ok(());
        }
        let args = Args::parse(&argv[1..])?;
        if matches!(cmd.as_str(), "load" | "run") {
            raise_nofile();
        }
        match cmd.as_str() {
            "load" => cmd_load(args),
            "run" => cmd_run(args),
            "report" => cmd_report(args),
            "profile-fold" => cmd_profile_fold(args),
            "profile-report" => cmd_profile_report(args),
            other => Err(format!("unknown command {other:?}; see --help")),
        }
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gluon-bench: {e}");
            ExitCode::from(2)
        }
    }
}
