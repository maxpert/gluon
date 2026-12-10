//! Slice 008 (RocksDB half), red tests: the RocksDB reference adapter.
//!
//! Gated behind the cargo feature `rocksdb`, which is off by default, so
//! the default build and tests never build RocksDB.
//!
//! 1. A smoke run of every workload at a tiny size against RocksDB in a
//!    temp dir; the runner's counts and the store's final contents are
//!    checked against a `BTreeMap` model, as `harness.rs` does for M0.
//! 2. The threaded runner leaves the same final state for 1 and 2 readers.
//!
//! Seeds: `GLUON_BENCH_SEED` for one, else `GLUON_BENCH_SEEDS` (default 2).

#![cfg(feature = "rocksdb")]

use std::collections::BTreeMap;
use std::env;
use std::fs as stdfs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_bench::engine::{Engine, IoProbe};
use gluon_bench::rocksdb_engine::{RocksConfig, RocksEngine};
use gluon_bench::runner::{OpCounts, run_engine};
use gluon_bench::threaded::{Threads, run_threaded_engine, split_ops};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, load_ops,
};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

const ZIPF: Distribution = Distribution::Zipf { theta: 0.99 };

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_BENCH_SEED") {
        return vec![s.parse().expect("GLUON_BENCH_SEED must be a u64")];
    }
    let n = env::var("GLUON_BENCH_SEEDS")
        .map(|s| s.parse().expect("GLUON_BENCH_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).map(|i| 0x20C5_0000 + i).collect()
}

fn tiny(seed: u64, distribution: Distribution) -> WorkloadSpec {
    WorkloadSpec {
        key_count: 120,
        key_size: 24,
        value_size: 40,
        op_count: 240,
        distribution,
        scan_len: 10,
        seed,
    }
}

/// Small buffers so a tiny load flushes into tables, and a small block
/// cache, so reads reach files.
fn small() -> RocksConfig {
    RocksConfig {
        write_buffer_bytes: 4 << 10,
        block_cache_bytes: 1 << 20,
        ..RocksConfig::default()
    }
}

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!(
            "gluon-bench-rocksdb-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = stdfs::remove_dir_all(&p);
        stdfs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = stdfs::remove_dir_all(&self.0);
    }
}

/// Applies `op` to the model and tallies what the runner must report.
fn apply(model: &mut Model, op: &Op, c: &mut OpCounts) {
    c.ops += 1;
    match op {
        Op::Read { key } => {
            c.reads += 1;
            c.read_hits += u64::from(model.contains_key(key));
        }
        Op::Insert { key, value } | Op::Update { key, value } => {
            c.writes += 1;
            model.insert(key.clone(), value.clone());
        }
        Op::ReadModifyWrite { key, value } => {
            c.reads += 1;
            c.read_hits += u64::from(model.contains_key(key));
            c.writes += 1;
            model.insert(key.clone(), value.clone());
        }
        Op::Scan { start, limit } => {
            c.scans += 1;
            c.scanned_entries += model.range(start.clone()..).take(*limit).count() as u64;
        }
        Op::ScanAll => {
            c.scans += 1;
            c.scanned_entries += model.len() as u64;
        }
    }
}

fn apply_all(model: &mut Model, ops: &[Op]) -> OpCounts {
    let mut c = OpCounts::default();
    for op in ops {
        apply(model, op, &mut c);
    }
    c
}

fn dump(e: &RocksEngine, ctx: &str) -> Pairs {
    e.scan(&[], usize::MAX)
        .unwrap_or_else(|err| panic!("{ctx}: scan: {err}"))
}

fn pairs(model: &Model) -> Pairs {
    model.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// A RocksDB store in `dir`, loaded with `spec`'s keys, flushed and
/// settled. Returns the engine and the model.
fn loaded(dir: &TempDir, spec: &WorkloadSpec, ctx: &str) -> (RocksEngine, Model) {
    let e = RocksEngine::open(&dir.0.join("db"), &small())
        .unwrap_or_else(|err| panic!("{ctx}: open: {err}"));
    let load: Vec<Op> = load_ops(spec, LoadOrder::Sequential).collect();
    let mut model = Model::new();
    let expect = apply_all(&mut model, &load);
    let r = run_engine(&e, load, &e).unwrap_or_else(|err| panic!("{ctx}: load: {err}"));
    assert_eq!(r.counts, expect, "{ctx}: load counts");
    assert_eq!(model.len() as u64, spec.key_count, "{ctx}: load size");
    e.flush_and_settle()
        .unwrap_or_else(|err| panic!("{ctx}: settle: {err}"));
    (e, model)
}

fn smoke(w: Workload) {
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let ctx = format!("seed {seed} {w} {dist:?}");
            let spec = tiny(seed, dist);
            let dir = TempDir::new("smoke");
            let (e, mut model) = loaded(&dir, &spec, &ctx);

            let ops: Vec<Op> = generate(w, &spec).collect();
            assert_eq!(ops.len() as u64, spec.op_count, "{ctx}: op count");
            let expect = apply_all(&mut model, &ops);
            let before = e.counts();
            let r = run_engine(&e, ops, &e).unwrap_or_else(|err| panic!("{ctx}: run: {err}"));
            let after = e.counts();

            assert_eq!(r.counts, expect, "{ctx}: result counts");
            assert_eq!(dump(&e, &ctx), pairs(&model), "{ctx}: store contents");
            assert!(r.latency.p50_ns <= r.latency.p99_ns, "{ctx}: p50 > p99");
            assert!(r.latency.p99_ns <= r.latency.p999_ns, "{ctx}: p99 > p99.9");
            assert!(r.elapsed_ns > 0, "{ctx}: elapsed");

            // The report's I/O is the probe's delta over the run.
            assert_eq!(r.io.read_ops, after.read_ops - before.read_ops, "{ctx}");
            assert_eq!(r.io.read_bytes, after.read_bytes - before.read_bytes);
            let queries = r.counts.reads + r.counts.scans;
            let rpq = if queries == 0 {
                0.0
            } else {
                r.io.read_ops as f64 / queries as f64
            };
            assert_eq!(r.reads_per_query, rpq, "{ctx}: reads per query");
            if matches!(w, Workload::ReadRandom | Workload::ScanAll) {
                assert!(r.io.read_ops > 0, "{ctx}: reads of flushed data did no I/O");
            }
        }
    }
}

macro_rules! smoke_tests {
    ($($name:ident => $w:expr,)*) => {
        $(
            #[test]
            fn $name() {
                smoke($w);
            }
        )*

        #[test]
        fn smoke_tests_cover_every_workload() {
            let covered = [$($w),*];
            for w in Workload::ALL {
                assert!(covered.contains(&w), "{w} has no RocksDB smoke test");
            }
        }
    };
}

smoke_tests! {
    smoke_ycsb_a => Workload::YcsbA,
    smoke_ycsb_b => Workload::YcsbB,
    smoke_ycsb_c => Workload::YcsbC,
    smoke_ycsb_d => Workload::YcsbD,
    smoke_ycsb_e => Workload::YcsbE,
    smoke_ycsb_f => Workload::YcsbF,
    smoke_fillrandom => Workload::FillRandom,
    smoke_readrandom => Workload::ReadRandom,
    smoke_readmissing => Workload::ReadMissing,
    smoke_scanall => Workload::ScanAll,
}

#[test]
fn engine_trait_get_write_scan_by_hand() {
    let dir = TempDir::new("hand");
    let e = RocksEngine::open(&dir.0.join("db"), &small()).expect("open");
    assert_eq!(e.get(b"a").expect("get"), None);
    e.write_batch(&[
        (b"b".as_slice(), b"2".as_slice()),
        (b"a".as_slice(), b"1".as_slice()),
        (b"c".as_slice(), b"3".as_slice()),
    ])
    .expect("write");
    e.write_batch(&[(b"b".as_slice(), b"22".as_slice())])
        .expect("write");
    assert_eq!(e.get(b"b").expect("get"), Some(b"22".to_vec()));
    assert_eq!(
        e.scan(b"b", 10).expect("scan"),
        vec![
            (b"b".to_vec(), b"22".to_vec()),
            (b"c".to_vec(), b"3".to_vec())
        ]
    );
    assert_eq!(e.scan(b"a", 1).expect("scan").len(), 1);
    assert!(e.scan(b"d", 5).expect("scan").is_empty());
    e.flush_and_settle().expect("settle");
    assert_eq!(e.get(b"a").expect("get"), Some(b"1".to_vec()));
}

/// Reads and writes of one threaded case.
fn case(seed: u64, w: Workload, with_writer: bool) -> Option<(WorkloadSpec, Vec<Op>, Vec<Op>)> {
    let spec = tiny(seed, ZIPF);
    let (reads, mut writes) = split_ops(generate(w, &spec));
    let own = !writes.is_empty();
    if !with_writer && own {
        return None;
    }
    if with_writer && !own {
        writes = generate(Workload::FillRandom, &spec).collect();
    }
    Some((spec, reads, writes))
}

fn run_case(
    spec: &WorkloadSpec,
    reads: &[Op],
    writes: &[Op],
    n: usize,
    m: usize,
    ctx: &str,
) -> Pairs {
    let dir = TempDir::new("threaded");
    let (e, mut model) = loaded(&dir, spec, ctx);
    let r = run_threaded_engine(
        &e,
        reads.to_vec(),
        writes.to_vec(),
        Threads {
            readers: n,
            writers: m,
        },
        &e,
    )
    .unwrap_or_else(|err| panic!("{ctx}: run: {err}"));
    assert_eq!(r.read_counts.ops, reads.len() as u64, "{ctx}: read ops");
    assert_eq!(r.write_counts.ops, writes.len() as u64, "{ctx}: write ops");
    assert_eq!(r.read_counts.read_hits, r.read_counts.reads, "{ctx}: hits");
    for op in writes {
        apply(&mut model, op, &mut OpCounts::default());
    }
    let state = dump(&e, ctx);
    assert_eq!(
        state,
        pairs(&model),
        "{ctx}: final state differs from model"
    );
    state
}

#[test]
fn threaded_final_state_matches_across_reader_counts_with_one_writer() {
    for seed in seeds(2) {
        for w in [
            Workload::ReadRandom,
            Workload::YcsbB,
            Workload::YcsbC,
            Workload::YcsbE,
        ] {
            let (spec, reads, writes) = case(seed, w, true).expect("case");
            let one = run_case(&spec, &reads, &writes, 1, 1, &format!("{seed} {w} r1"));
            let two = run_case(&spec, &reads, &writes, 2, 1, &format!("{seed} {w} r2"));
            assert_eq!(one, two, "seed {seed} {w}: 2 readers differ from 1");
        }
    }
}

#[test]
fn threaded_final_state_read_only() {
    for seed in seeds(2) {
        for w in [Workload::ReadRandom, Workload::YcsbC] {
            let (spec, reads, writes) = case(seed, w, false).expect("case");
            assert!(writes.is_empty());
            let a = run_case(&spec, &reads, &writes, 1, 0, "ro 1");
            let b = run_case(&spec, &reads, &writes, 2, 0, "ro 2");
            assert_eq!(a, b, "seed {seed} {w}");
        }
    }
}
