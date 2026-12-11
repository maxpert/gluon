//! Slice 013, added by the implementer: every option the head-to-head
//! added is parsed by the command line and applied by the engine.
//!
//! - Gluon: `--block-cache`, `--uncached`, `--warmup-pct`, and the cache
//!   accounting of the meta line.
//! - RocksDB (feature `rocksdb`): the parity options, read back from the
//!   `OPTIONS` file RocksDB persists and from its `LOG` (cache type and
//!   shard bits), and the cache accounting (`GetUsage`, `GetPinnedUsage`,
//!   entry stats, table-reader memory).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_bench::engine::gluon_index_filter_bytes;
use gluon_bench::record::RunRecord;
use serde_json::Value;

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("gluon-h2h-{}-{tag}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }

    fn s(&self) -> &str {
        self.0.to_str().expect("utf-8 temp dir")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench")
}

fn ok(args: &[&str]) {
    let r = bin(args);
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

/// Records and meta lines of an output file, in order.
fn lines(path: &PathBuf) -> (Vec<RunRecord>, Vec<Value>) {
    let text = fs::read_to_string(path).expect("read out");
    let mut recs = Vec::new();
    let mut metas = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        if let Ok(r) = RunRecord::from_json_line(l) {
            recs.push(r);
        } else {
            let v: Value = serde_json::from_str(l).expect("json");
            assert_eq!(v["kind"], "meta", "{l}");
            metas.push(v);
        }
    }
    (recs, metas)
}

fn setting<'a>(meta: &'a Value, key: &str) -> Option<&'a str> {
    meta["settings"]
        .as_array()?
        .iter()
        .find(|p| p[0] == key)
        .and_then(|p| p[1].as_str())
}

/// A small dataset whose load leaves several tables (64 KiB memtables).
const SMALL: &[&str] = &[
    "--keys",
    "20000",
    "--value-size",
    "100",
    "--memtable-bytes",
    "64K",
    "--table-bytes",
    "64K",
];

#[test]
fn gluon_block_cache_and_uncached_are_applied() {
    let t = TempDir::new("gluon");
    let out = t.0.join("out.jsonl");
    let o = out.to_str().unwrap();
    let dir = t.0.join("data");
    let d = dir.to_str().unwrap();
    ok(&[
        &[
            "load",
            "--dir",
            d,
            "--block-cache",
            "1M",
            "--uncached",
            "--out",
            o,
        ][..],
        SMALL,
    ]
    .concat());
    ok(&[
        "run",
        "readrandom",
        "--dir",
        d,
        "--ops",
        "4000",
        "--dist",
        "uniform",
        "--block-cache",
        "1M",
        "--uncached",
        "--memtable-bytes",
        "64K",
        "--out",
        o,
    ]);
    // No cache: nothing is charged.
    ok(&[
        "run",
        "readrandom",
        "--dir",
        d,
        "--ops",
        "2000",
        "--block-cache",
        "0",
        "--memtable-bytes",
        "64K",
        "--out",
        o,
    ]);
    let (recs, metas) = lines(&out);
    assert_eq!(recs.len(), 3);
    assert_eq!(metas.len(), 3);

    assert_eq!(recs[0].engine, "gluon-1m-cache");
    assert_eq!(recs[0].io_mode, "uncached");
    assert_eq!(metas[0]["io_mode"], "uncached");
    assert_eq!(
        setting(&metas[0], "fs"),
        Some("StdFs::uncached (F_NOCACHE on *.gtb)")
    );
    assert_eq!(setting(&metas[0], "block_cache_bytes"), Some("1048576"));

    // The run read through a 1 MiB cache: it charged something, within
    // the capacity, over the shards `shard_count` gives for 1 MiB (2).
    let cache = &metas[1]["cache"];
    assert_eq!(cache["kind"], "gluon-clock");
    assert_eq!(cache["capacity_bytes"], 1 << 20);
    let usage = cache["usage_bytes"].as_u64().expect("usage");
    assert!(usage > 0, "a 1 MiB cache charged nothing: {cache}");
    assert!(usage <= 1 << 20, "usage {usage} over capacity");
    assert_eq!(cache["shards"], 2);
    assert!(cache["index_filter_bytes"].as_u64().expect("index") > 0);
    assert!(metas[1]["cache_after_warmup"]["usage_bytes"].as_u64() > Some(0));
    assert_eq!(metas[1]["warmup_ops"], 400, "10% of --ops by default");
    assert!(metas[1]["rss_after_open"].as_u64() > Some(0));
    assert!(metas[1]["peak_rss_bytes"].as_u64() > Some(0));

    assert_eq!(recs[2].engine, "gluon-0m-cache");
    assert_eq!(recs[2].io_mode, "buffered");
    assert_eq!(metas[2]["cache"]["usage_bytes"], 0);
    assert_eq!(metas[2]["cache"]["shards"], Value::Null);
}

/// `--warmup-scan` scans every key once before the timed pass, and the
/// scan fills the cache: with a cache larger than the data, the timed
/// reads then do no I/O.
#[test]
fn warmup_scan_fills_the_cache() {
    let t = TempDir::new("warmscan");
    let out = t.0.join("out.jsonl");
    let o = out.to_str().unwrap();
    let dir = t.0.join("data");
    let d = dir.to_str().unwrap();
    ok(&[&["load", "--dir", d][..], SMALL].concat());
    for extra in [&["--warmup-scan"][..], &["--warmup-pct", "0"][..]] {
        ok(&[
            &[
                "run",
                "readrandom",
                "--dir",
                d,
                "--ops",
                "3000",
                "--dist",
                "uniform",
                "--uncached",
                "--block-cache",
                "64M",
                "--memtable-bytes",
                "64K",
                "--out",
                o,
            ][..],
            extra,
        ]
        .concat());
    }
    let (recs, metas) = lines(&out);
    let (warm, cold) = (&metas[0], &metas[1]);
    assert_eq!(warm["warmup_kind"], "scan");
    assert_eq!(warm["warmup_scanned_entries"], 20_000);
    assert_eq!(warm["warmup_ops"], 0);
    assert!(warm["warmup_ns"].as_u64() > Some(0));
    let filled = warm["cache_after_warmup"]["usage_bytes"].as_u64().unwrap();
    // 20,000 pairs of 116 bytes: about 2.3 MB of blocks, all cached.
    assert!(filled > 2_000_000, "the scan cached only {filled} bytes");
    assert_eq!(recs[0].read_ops, 0, "warm reads did I/O");
    assert_eq!(cold["warmup_kind"], "ops");
    assert_eq!(cold["cache_after_warmup"]["usage_bytes"], 0);
    assert!(recs[1].read_ops > 0);
}

/// Every run records the cores it kept busy and its thread counts; a
/// threaded run's peak includes its reader and writer threads.
#[test]
fn runs_record_cpu_cores_and_threads() {
    let t = TempDir::new("cores");
    let out = t.0.join("out.jsonl");
    let o = out.to_str().unwrap();
    let d = t.s();
    ok(&["load", "--dir", d, "--keys", "20000"]);
    ok(&[
        "run",
        "readrandom",
        "--dir",
        d,
        "--ops",
        "200000",
        "--out",
        o,
    ]);
    ok(&[
        "run",
        "ycsb-c",
        "--dir",
        d,
        "--ops",
        "400000",
        "--readers",
        "3",
        "--writers",
        "1",
        "--out",
        o,
    ]);
    let (_, metas) = lines(&out);
    for (m, min_threads) in [(&metas[0], 1), (&metas[1], 1 + 3 + 1)] {
        let c = m["cpu_cores"].as_f64().expect("cpu_cores");
        assert!(c > 0.05 && c < 64.0, "{c}");
        assert!(m["threads_after_open"].as_u64() >= Some(1));
        let p = m["threads_peak"].as_u64().expect("threads_peak");
        assert!(p >= min_threads, "peak {p} < {min_threads}");
    }
}

#[test]
fn warmup_pct_is_parsed_and_bounded() {
    let t = TempDir::new("warm");
    let out = t.0.join("out.jsonl");
    let o = out.to_str().unwrap();
    let d = t.s();
    ok(&["load", "--dir", d, "--keys", "500", "--out", o]);
    ok(&[
        "run",
        "ycsb-b",
        "--dir",
        d,
        "--ops",
        "300",
        "--warmup-pct",
        "0",
        "--out",
        o,
    ]);
    ok(&[
        "run",
        "ycsb-c",
        "--dir",
        d,
        "--ops",
        "300",
        "--warmup-pct",
        "50",
        "--out",
        o,
    ]);
    // A read-only threaded run warms up with reads only.
    ok(&[
        "run",
        "ycsb-b",
        "--dir",
        d,
        "--ops",
        "2000",
        "--readers",
        "2",
        "--writers",
        "0",
        "--out",
        o,
    ]);
    let (recs, metas) = lines(&out);
    assert_eq!(recs.len(), 4);
    assert_eq!(metas[1]["warmup_ops"], 0);
    assert_eq!(metas[2]["warmup_ops"], 150);
    let w = metas[3]["warmup_ops"].as_u64().expect("warmup ops");
    assert!(w > 150 && w < 200, "the reads of 200 YCSB B ops: {w}");
    // The timed pass is the same size with or without a warm-up.
    assert_eq!(recs[1].ops, 300);
    assert_eq!(recs[2].ops, 300);

    let bad = bin(&["run", "ycsb-c", "--dir", d, "--warmup-pct", "101"]);
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn rocks_options_are_rejected_for_gluon_and_bad_values_fail() {
    let t = TempDir::new("bad");
    let d = t.s();
    for args in [
        &["load", "--dir", d, "--rocks-default-readahead"][..],
        &["load", "--dir", d, "--rocks-jobs", "2"][..],
        &[
            "load",
            "--dir",
            d,
            "--engine",
            "rocksdb",
            "--rocks-cache",
            "clock",
        ][..],
        &["load", "--dir", d, "--block-cache", "lots"][..],
    ] {
        let r = bin(args);
        assert_eq!(r.status.code(), Some(2), "{args:?} should fail cleanly");
    }
    // Nothing was created by a refused command.
    assert!(!t.0.join("db").exists());
}

#[test]
fn index_filter_bytes_reads_footers_and_rejects_short_tables() {
    let t = TempDir::new("footer");
    let d = t.s();
    ok(&[&["load", "--dir", d][..], SMALL].concat());
    let db = t.0.join("db");
    let n = gluon_index_filter_bytes(&db).expect("footers");
    // At least the filter: 10 bits per key over 20,000 keys.
    assert!(n >= 20_000 * 10 / 8, "{n}");
    fs::write(db.join("999999.gtb"), [0u8; 10]).expect("write");
    assert!(gluon_index_filter_bytes(&db).is_err());
}

#[cfg(feature = "rocksdb")]
mod rocks {
    use super::*;
    use gluon_bench::engine::Engine;
    use gluon_bench::rocksdb_engine::{
        RocksCacheKind, RocksConfig, RocksEngine, entry_stats_data_blocks, log_shard_bits,
        option_in,
    };

    const DB: &str = "DBOptions";
    const CF: &str = "CFOptions \"default\"";
    const TABLE: &str = "TableOptions/BlockBasedTable \"default\"";

    fn filled(dir: &TempDir, cfg: &RocksConfig) -> RocksEngine {
        let e = RocksEngine::open(&dir.0.join("db"), cfg).expect("open");
        let v = vec![7u8; 100];
        for i in 0..20_000u32 {
            let k = format!("key{i:012}");
            e.write_batch(&[(k.as_bytes(), &v)]).expect("put");
        }
        e.flush_and_settle().expect("settle");
        e
    }

    fn opt(e: &RocksEngine, section: &str, key: &str) -> String {
        e.applied_option(section, key)
            .unwrap_or_else(|| panic!("{section} {key} missing"))
    }

    #[test]
    fn parity_options_are_applied() {
        let t = TempDir::new("rocks-parity");
        let cfg = RocksConfig {
            cache_kind: RocksCacheKind::Lru,
            ..RocksConfig::default()
        };
        let e = filled(&t, &cfg);
        assert_eq!(opt(&e, DB, "use_direct_reads"), "true");
        assert_eq!(
            opt(&e, DB, "use_direct_io_for_flush_and_compaction"),
            "true"
        );
        assert_eq!(opt(&e, DB, "compaction_readahead_size"), "0");
        assert_eq!(opt(&e, CF, "max_write_buffer_number"), "2");
        assert_eq!(opt(&e, CF, "write_buffer_size"), (64u64 << 20).to_string());
        assert_eq!(opt(&e, CF, "level0_file_num_compaction_trigger"), "4");
        assert_eq!(opt(&e, CF, "level_compaction_dynamic_level_bytes"), "false");
        assert_eq!(
            opt(&e, CF, "max_bytes_for_level_base"),
            (256u64 << 20).to_string()
        );
        assert_eq!(
            opt(&e, CF, "target_file_size_base"),
            (64u64 << 20).to_string()
        );
        assert_eq!(opt(&e, CF, "compression"), "kNoCompression");
        assert_eq!(opt(&e, TABLE, "block_size"), "4096");
        assert_eq!(opt(&e, TABLE, "cache_index_and_filter_blocks"), "false");
        assert_eq!(opt(&e, TABLE, "max_auto_readahead_size"), "0");
        assert_eq!(opt(&e, TABLE, "whole_key_filtering"), "true");
        assert!(opt(&e, TABLE, "filter_policy").contains("bloomfilter"));
        // The cache built is an LRU cache, with RocksDB's default shard
        // bits for 8 MiB (512 KiB per shard: 16 shards).
        assert_eq!(e.cache_name().as_deref(), Some("LRUCache"));
        assert_eq!(e.cache_shard_bits(), Some(4));
    }

    #[test]
    fn hyperclock_and_default_readahead_are_applied() {
        let t = TempDir::new("rocks-hcc");
        let cfg = RocksConfig {
            cache_kind: RocksCacheKind::HyperClock,
            block_cache_bytes: 64 << 20,
            default_readahead: true,
            direct_io: false,
            ..RocksConfig::default()
        };
        let e = filled(&t, &cfg);
        assert!(
            e.cache_name()
                .is_some_and(|n| n.contains("HyperClockCache")),
            "{:?}",
            e.cache_name()
        );
        // HyperClock's default shards are at least 32 MiB: 2 for 64 MiB.
        assert_eq!(e.cache_shard_bits(), Some(1));
        assert_eq!(opt(&e, TABLE, "max_auto_readahead_size"), "262144");
        assert_ne!(opt(&e, DB, "compaction_readahead_size"), "0");
        assert_eq!(opt(&e, DB, "use_direct_reads"), "false");
    }

    #[test]
    fn cache_report_has_usage_pinned_and_entries() {
        for kind in [RocksCacheKind::Lru, RocksCacheKind::HyperClock] {
            let t = TempDir::new("rocks-report");
            let cfg = RocksConfig {
                cache_kind: kind,
                block_cache_bytes: 4 << 20,
                ..RocksConfig::default()
            };
            let e = filled(&t, &cfg);
            for i in (0..20_000u32).step_by(7) {
                let k = format!("key{i:012}");
                assert!(e.get(k.as_bytes()).expect("get").is_some());
            }
            // RocksDB re-collects `block-cache-entry-stats` at most every
            // 10 s on a foreground call, and it collected once on open.
            std::thread::sleep(std::time::Duration::from_secs(11));
            let r = e.cache_report();
            assert_eq!(r.kind, format!("rocksdb-{}", kind.name()));
            assert_eq!(r.capacity_bytes, 4 << 20);
            assert!(r.usage_bytes > 0, "{kind:?}: {r:?}");
            assert!(r.usage_bytes <= 4 << 20, "{kind:?}: {r:?}");
            let pinned = r.pinned_usage_bytes.expect("pinned");
            assert!(pinned <= r.usage_bytes, "{kind:?}: {r:?}");
            assert!(r.data_block_entries.unwrap_or(0) > 0, "{kind:?}: {r:?}");
            assert!(r.index_filter_bytes.unwrap_or(0) > 0, "{kind:?}: {r:?}");
            assert!(r.shards.is_some(), "{kind:?}: {r:?}");
            assert!(r.charge_policy.contains("kFullChargeCacheMetadata"));
        }
    }

    #[test]
    fn cli_applies_rocks_options() {
        let t = TempDir::new("rocks-cli");
        let out = t.0.join("out.jsonl");
        let o = out.to_str().unwrap();
        let dir = t.0.join("data");
        let d = dir.to_str().unwrap();
        ok(&[
            "load",
            "--dir",
            d,
            "--keys",
            "5000",
            "--engine",
            "rocksdb",
            "--rocks-cache",
            "lru",
            "--block-cache",
            "2M",
            "--uncached",
            "--out",
            o,
        ]);
        ok(&[
            "run",
            "ycsb-e",
            "--dir",
            d,
            "--ops",
            "200",
            "--engine",
            "rocksdb",
            "--rocks-cache",
            "hyperclock",
            "--rocks-default-readahead",
            "--out",
            o,
        ]);
        let (recs, metas) = lines(&out);
        assert_eq!(recs[0].engine, "rocksdb-lru-2m-cache");
        assert_eq!(recs[0].io_mode, "uncached");
        assert_eq!(setting(&metas[0], "use_direct_reads"), Some("true"));
        assert_eq!(
            setting(&metas[0], "use_direct_io_for_flush_and_compaction"),
            Some("true")
        );
        assert_eq!(setting(&metas[0], "max_auto_readahead_size"), Some("0"));
        assert_eq!(setting(&metas[0], "block_cache_name"), Some("LRUCache"));
        assert_eq!(setting(&metas[0], "block_cache_num_shard_bits"), Some("2"));
        assert_eq!(metas[0]["cache"]["kind"], "rocksdb-lru");

        assert_eq!(recs[1].engine, "rocksdb-hyperclock-8m-cache-ra");
        assert_eq!(recs[1].io_mode, "buffered");
        assert_eq!(setting(&metas[1], "use_direct_reads"), Some("false"));
        assert_eq!(
            setting(&metas[1], "max_auto_readahead_size"),
            Some("262144")
        );
        assert!(metas[1]["cache"]["pinned_usage_bytes"].is_u64());
        assert_eq!(metas[1]["warmup_ops"], 20);
    }

    #[test]
    fn parsers_of_rocksdb_text() {
        let options =
            "[DBOptions]\n  use_direct_reads=true\n  x=1\n\n[CFOptions \"default\"]\n  x=2\n";
        assert_eq!(option_in(options, "DBOptions", "x").as_deref(), Some("1"));
        assert_eq!(
            option_in(options, "CFOptions \"default\"", "x").as_deref(),
            Some("2")
        );
        assert_eq!(option_in(options, "Nope", "x"), None);
        assert_eq!(option_in("", "DBOptions", "x"), None);

        let log = "  num_shard_bits : 9\n  block_cache_options:\n    capacity : 8388608\n    num_shard_bits : 4\n";
        assert_eq!(log_shard_bits(log), Some(4));
        assert_eq!(
            log_shard_bits("block_cache_options:\n num_shard_bits : x\n"),
            None
        );
        assert_eq!(log_shard_bits(""), None);

        let fresh = "Block cache LRUCache@0x1 capacity: 8.00 MB collections: 2 last_copies: 0 last_secs: 0.001\nBlock cache entry stats(count,size,portion): DataBlock(1234,4.80 MB,60%) Misc(1,0.00 KB,0%)\n";
        assert_eq!(entry_stats_data_blocks(fresh), Some(1234));
        // A reused (stale) collection is not reported.
        let stale = fresh.replace("last_copies: 0", "last_copies: 3");
        assert_eq!(entry_stats_data_blocks(&stale), None);
        let empty = "Block cache X collections: 1 last_copies: 0 last_secs: 0\nBlock cache entry stats(count,size,portion): Misc(1,0.00 KB,0%)\n";
        assert_eq!(entry_stats_data_blocks(empty), Some(0));
        assert_eq!(entry_stats_data_blocks("last_copies: 0 DataBlock("), None);
        assert_eq!(entry_stats_data_blocks("last_copies: x"), None);
        assert_eq!(entry_stats_data_blocks(""), None);
    }
}
