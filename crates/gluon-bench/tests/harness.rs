//! Slice 007 (bench crate and the M0 baseline): red tests.
//!
//! Pins the public seams of `gluon-bench` (see the module docs in `src/`)
//! and the slice's acceptance criteria:
//!
//! 1. A smoke test per workload (`smoke_*`) runs it at a tiny size under
//!    `SimFs` and checks the runner's result counts against a `BTreeMap`
//!    model, then the store's contents against the model.
//! 2. The counting wrapper's counts equal what the test computes for a
//!    scripted sequence of `Fs` calls, exactly (`counting_fs_*`), with the
//!    written bytes cross-checked against the files `SimFs` holds.
//! 3. Canary: a test `Fs` that reads every block twice doubles the reported
//!    reads per query (`canary_*`).
//! 4. Determinism: the same seed gives the same op sequence, a different
//!    seed a different one (`determinism_*`), and the same run gives the
//!    same counts and I/O.
//!
//! Also: workload shapes and mixes, key distributions, the histogram, the
//! process metrics, the JSON-line record and the binary's `--help`.
//!
//! Seeds: `GLUON_BENCH_SEEDS=n` (default 2 for runs, 8 for `Fs` scripts),
//! `GLUON_BENCH_SEED=n` replays one. Every failure message names its seed.
//! Nothing here runs a benchmark: sizes are tiny and nothing asserts on
//! time beyond ordering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gluon_bench::counting_fs::{CountingFs, IoCounts};
use gluon_bench::histogram::LatencyHistogram;
use gluon_bench::process;
use gluon_bench::record::{RunRecord, format_table};
use gluon_bench::runner::{OpCounts, RunReport, run};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, key, load_ops,
};
use gluon_storage::fs::{Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Options};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const DIR: &str = "/bench";
const ZIPF: Distribution = Distribution::Zipf { theta: 0.99 };

// ---------------------------------------------------------------------------
// Helpers

/// Seeds for this run: `GLUON_BENCH_SEED` alone, else `GLUON_BENCH_SEEDS`
/// of them (default `default`).
fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_BENCH_SEED") {
        return vec![s.parse().expect("GLUON_BENCH_SEED must be a u64")];
    }
    let n = env::var("GLUON_BENCH_SEEDS")
        .map(|s| s.parse().expect("GLUON_BENCH_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).map(|i| 0x0B3E_0000 + i).collect()
}

fn first_seed() -> u64 {
    seeds(1).first().copied().unwrap_or(0x0B3E_0000)
}

/// Small engine sizes, so loads flush and compact into several tables.
fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

/// The tiny spec of the runner tests.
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

/// The larger spec of the generator tests (no engine involved).
fn big(seed: u64, distribution: Distribution) -> WorkloadSpec {
    WorkloadSpec {
        key_count: 1000,
        key_size: 24,
        value_size: 16,
        op_count: 20_000,
        distribution,
        scan_len: 50,
        seed,
    }
}

fn ops_of(w: Workload, spec: &WorkloadSpec) -> Vec<Op> {
    generate(w, spec).collect()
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

fn open_db(fs: Arc<dyn Fs>, ctx: &str) -> Db {
    Db::open(fs, Path::new(DIR), small()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

fn dump(db: &Db, ctx: &str) -> Vec<(Vec<u8>, Vec<u8>)> {
    db.scan(&[], None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"))
}

fn model_pairs(model: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    model.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn queries(c: &OpCounts) -> u64 {
    c.reads + c.scans
}

/// What `RunReport::reads_per_query` must be for `r`.
fn expected_rpq(r: &RunReport) -> f64 {
    let q = queries(&r.counts);
    if q == 0 {
        0.0
    } else {
        r.io.read_ops as f64 / q as f64
    }
}

/// A store loaded (sequentially) with `spec`'s keys, through `fs`, then
/// flushed so that reads reach tables. Returns the db and the model.
fn loaded(fs: Arc<dyn Fs>, io: &CountingFs, spec: &WorkloadSpec, ctx: &str) -> (Db, Model) {
    let db = open_db(fs, ctx);
    let load: Vec<Op> = load_ops(spec, LoadOrder::Sequential).collect();
    let mut model = Model::new();
    let expect = apply_all(&mut model, &load);
    let r = run(&db, load, io).unwrap_or_else(|e| panic!("{ctx}: load: {e}"));
    assert_eq!(r.counts, expect, "{ctx}: load counts");
    assert_eq!(
        model.len() as u64,
        spec.key_count,
        "{ctx}: load must insert every key once"
    );
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    (db, model)
}

fn kind(op: &Op) -> &'static str {
    match op {
        Op::Read { .. } => "read",
        Op::Insert { .. } => "insert",
        Op::Update { .. } => "update",
        Op::ReadModifyWrite { .. } => "rmw",
        Op::Scan { .. } => "scan",
        Op::ScanAll => "scanall",
    }
}

fn kinds(ops: &[Op]) -> BTreeMap<&'static str, u64> {
    let mut m = BTreeMap::new();
    for op in ops {
        *m.entry(kind(op)).or_insert(0) += 1;
    }
    m
}

/// Op kinds each workload may generate.
fn allowed(w: Workload) -> &'static [&'static str] {
    match w {
        Workload::YcsbA | Workload::YcsbB => &["read", "update"],
        Workload::YcsbC | Workload::ReadRandom | Workload::ReadMissing => &["read"],
        Workload::YcsbD => &["read", "insert"],
        Workload::YcsbE => &["scan", "insert"],
        Workload::YcsbF => &["read", "rmw"],
        Workload::FillRandom => &["insert"],
        Workload::ScanAll => &["scanall"],
    }
}

/// Checks every op of `ops` against the rules of `src/workload.rs`, walking
/// a model of the live key set that starts as the loaded keys.
fn check_shape(w: Workload, spec: &WorkloadSpec, ops: &[Op], ctx: &str) {
    assert_eq!(ops.len() as u64, spec.op_count, "{ctx}: op count");
    let loaded: BTreeSet<Vec<u8>> = (0..spec.key_count).map(|i| key(i, spec.key_size)).collect();
    let lo = loaded.first().cloned();
    let hi = loaded.last().cloned();
    let mut live = loaded.clone();
    for (n, op) in ops.iter().enumerate() {
        let ctx = format!("{ctx}: op {n} {op:?}");
        assert!(allowed(w).contains(&kind(op)), "{ctx}: kind not allowed");
        match op {
            Op::Read { key } => {
                assert_eq!(key.len(), spec.key_size, "{ctx}: key size");
                if w == Workload::ReadMissing {
                    assert!(!live.contains(key), "{ctx}: missing key exists");
                    let (lo, hi) = (lo.as_ref().unwrap(), hi.as_ref().unwrap());
                    assert!(
                        lo < key && key < hi,
                        "{ctx}: missing key outside the loaded range"
                    );
                } else {
                    assert!(
                        live.contains(key),
                        "{ctx}: read of a key that does not exist"
                    );
                }
            }
            Op::Update { key, value } | Op::ReadModifyWrite { key, value } => {
                assert_eq!(key.len(), spec.key_size, "{ctx}: key size");
                assert_eq!(value.len(), spec.value_size, "{ctx}: value size");
                assert!(
                    live.contains(key),
                    "{ctx}: update of a key that does not exist"
                );
            }
            Op::Insert { key, value } => {
                assert_eq!(key.len(), spec.key_size, "{ctx}: key size");
                assert_eq!(value.len(), spec.value_size, "{ctx}: value size");
                if w == Workload::FillRandom {
                    assert!(
                        loaded.contains(key),
                        "{ctx}: fillrandom key outside key space"
                    );
                } else {
                    assert!(!live.contains(key), "{ctx}: insert of an existing key");
                    live.insert(key.clone());
                }
            }
            Op::Scan { start, limit } => {
                assert_eq!(start.len(), spec.key_size, "{ctx}: key size");
                assert!(
                    live.contains(start),
                    "{ctx}: scan from a key that does not exist"
                );
                assert!(
                    (1..=spec.scan_len).contains(limit),
                    "{ctx}: scan limit outside 1..=scan_len"
                );
            }
            Op::ScanAll => {}
        }
    }
}

fn assert_fraction(ctx: &str, part: u64, total: u64, want: f64, tol: f64) {
    let f = part as f64 / total as f64;
    assert!(
        (f - want).abs() <= tol,
        "{ctx}: fraction {f:.4} not within {tol} of {want}"
    );
}

// ---------------------------------------------------------------------------
// Workload names

#[test]
fn workload_names_round_trip() {
    let names = [
        "ycsb-a",
        "ycsb-b",
        "ycsb-c",
        "ycsb-d",
        "ycsb-e",
        "ycsb-f",
        "fillrandom",
        "readrandom",
        "readmissing",
        "scanall",
    ];
    assert_eq!(Workload::ALL.len(), names.len());
    for (w, name) in Workload::ALL.iter().zip(names) {
        assert_eq!(w.to_string(), name);
        assert_eq!(name.parse::<Workload>(), Ok(*w), "{name}");
    }
    for bad in ["", "ycsb-g", "YCSB-A", "fill", "scan all"] {
        assert!(bad.parse::<Workload>().is_err(), "{bad:?} must not parse");
    }
}

// ---------------------------------------------------------------------------
// Keys and load

#[test]
fn keys_have_the_size_and_preserve_index_order() {
    for size in [16usize, 24, 64] {
        let mut prev: Option<Vec<u8>> = None;
        for i in (0..2000u64).chain([u64::from(u32::MAX), 1 << 40]) {
            let k = key(i, size);
            assert_eq!(k.len(), size, "key({i}, {size})");
            if let Some(p) = &prev {
                assert!(p < &k, "key order breaks at {i} for size {size}");
            }
            prev = Some(k);
        }
    }
}

#[test]
fn sequential_load_inserts_every_key_in_order() {
    let spec = tiny(1, Distribution::Uniform);
    let ops: Vec<Op> = load_ops(&spec, LoadOrder::Sequential).collect();
    assert_eq!(ops.len() as u64, spec.key_count);
    for (i, op) in ops.iter().enumerate() {
        match op {
            Op::Insert { key: k, value } => {
                assert_eq!(k, &key(i as u64, spec.key_size), "op {i}");
                assert_eq!(value.len(), spec.value_size, "op {i}");
            }
            other => panic!("op {i}: load must insert, got {other:?}"),
        }
    }
}

#[test]
fn random_load_is_a_seeded_permutation() {
    for seed in seeds(2) {
        let spec = big(seed, Distribution::Uniform);
        let ops: Vec<Op> = load_ops(&spec, LoadOrder::Random).collect();
        assert_eq!(ops.len() as u64, spec.key_count, "seed {seed}");
        let mut got = Vec::new();
        for op in &ops {
            match op {
                Op::Insert { key, value } => {
                    assert_eq!(value.len(), spec.value_size, "seed {seed}");
                    got.push(key.clone());
                }
                other => panic!("seed {seed}: load must insert, got {other:?}"),
            }
        }
        let want: Vec<Vec<u8>> = (0..spec.key_count).map(|i| key(i, spec.key_size)).collect();
        assert_ne!(got, want, "seed {seed}: random load is in key order");
        got.sort();
        assert_eq!(
            got, want,
            "seed {seed}: random load is not a permutation of the keys"
        );
    }
}

#[test]
fn zero_value_size_and_zero_ops() {
    let spec = WorkloadSpec {
        value_size: 0,
        op_count: 0,
        ..tiny(3, ZIPF)
    };
    for w in Workload::ALL {
        assert!(
            generate(w, &spec).next().is_none(),
            "{w}: op_count 0 yields ops"
        );
    }
    let spec = WorkloadSpec {
        op_count: 300,
        ..spec
    };
    for w in Workload::ALL {
        check_shape(w, &spec, &ops_of(w, &spec), &format!("{w} value_size 0"));
    }
}

// ---------------------------------------------------------------------------
// Workload shapes and mixes

#[test]
fn every_workload_has_its_shape() {
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let spec = big(seed, dist);
            for w in Workload::ALL {
                let ctx = format!("seed {seed} {w} {dist:?}");
                check_shape(w, &spec, &ops_of(w, &spec), &ctx);
            }
        }
    }
}

#[test]
fn shapes_hold_with_the_fewest_keys() {
    // One loaded key (two for readmissing, which needs a key between).
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            for w in Workload::ALL {
                let key_count = if w == Workload::ReadMissing { 2 } else { 1 };
                let spec = WorkloadSpec {
                    key_count,
                    op_count: 200,
                    ..tiny(seed, dist)
                };
                let ctx = format!("seed {seed} {w} {dist:?} key_count {key_count}");
                check_shape(w, &spec, &ops_of(w, &spec), &ctx);
            }
        }
    }
}

#[test]
fn ycsb_mixes_have_their_proportions() {
    // (workload, minority kind, its fraction). Tolerances are many standard
    // deviations wide at 20,000 ops.
    let mixes = [
        (Workload::YcsbA, "update", 0.50, 0.05),
        (Workload::YcsbB, "update", 0.05, 0.02),
        (Workload::YcsbD, "insert", 0.05, 0.02),
        (Workload::YcsbE, "insert", 0.05, 0.02),
        (Workload::YcsbF, "rmw", 0.50, 0.05),
    ];
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let spec = big(seed, dist);
            for (w, minority, want, tol) in mixes {
                let ctx = format!("seed {seed} {w} {dist:?}");
                let k = kinds(&ops_of(w, &spec));
                let part = k.get(minority).copied().unwrap_or(0);
                assert_fraction(&ctx, part, spec.op_count, want, tol);
            }
        }
    }
}

/// Read counts per key of YCSB C.
fn read_histogram(spec: &WorkloadSpec) -> HashMap<Vec<u8>, u64> {
    let mut h = HashMap::new();
    for op in ops_of(Workload::YcsbC, spec) {
        if let Op::Read { key } = op {
            *h.entry(key).or_insert(0) += 1;
        }
    }
    h
}

#[test]
fn zipf_skews_and_uniform_spreads() {
    for seed in seeds(2) {
        // Uniform over 1,000 keys, 20,000 reads: about 20 per key.
        let spec = big(seed, Distribution::Uniform);
        let h = read_histogram(&spec);
        let top = h.values().copied().max().unwrap_or(0);
        assert!(
            h.len() > 900,
            "seed {seed}: uniform reads touch only {} keys",
            h.len()
        );
        assert!(
            top < spec.op_count / 200,
            "seed {seed}: uniform top key read {top} times"
        );

        // Zipf 0.99: the hottest key takes several percent even when
        // scrambled over a large item space (YCSB's ScrambledZipfian).
        let spec = big(seed, ZIPF);
        let h = read_histogram(&spec);
        let top = h.values().copied().max().unwrap_or(0);
        assert!(
            top > spec.op_count / 100,
            "seed {seed}: zipf top key read only {top} times"
        );
    }
}

#[test]
fn ycsb_d_reads_favour_the_latest_keys() {
    // Recency order: loaded keys by index, then D's inserts as they come.
    for seed in seeds(2) {
        let spec = big(seed, ZIPF);
        let mut order: Vec<Vec<u8>> = (0..spec.key_count).map(|i| key(i, spec.key_size)).collect();
        let mut pos: HashMap<Vec<u8>, usize> = order
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        let (mut reads, mut recent) = (0u64, 0u64);
        for op in ops_of(Workload::YcsbD, &spec) {
            match op {
                Op::Insert { key, .. } => {
                    pos.insert(key.clone(), order.len());
                    order.push(key);
                }
                Op::Read { key } => {
                    let p = *pos
                        .get(&key)
                        .unwrap_or_else(|| panic!("seed {seed}: read of a missing key"));
                    let rank = order.len() - 1 - p;
                    reads += 1;
                    recent += u64::from(rank < order.len() / 10);
                }
                other => panic!("seed {seed}: unexpected {other:?}"),
            }
        }
        // Uniform would give about 10%; "latest" over Zipf 0.99 about 70%.
        assert!(
            recent * 10 > reads * 4,
            "seed {seed}: only {recent} of {reads} reads hit the newest 10% of keys"
        );
    }
}

// ---------------------------------------------------------------------------
// Determinism (criterion 4)

#[test]
fn determinism_same_seed_same_ops() {
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let spec = tiny(seed, dist);
            for w in Workload::ALL {
                assert_eq!(
                    ops_of(w, &spec),
                    ops_of(w, &spec.clone()),
                    "seed {seed} {w} {dist:?}: same seed, different ops"
                );
            }
            for order in [LoadOrder::Sequential, LoadOrder::Random] {
                let a: Vec<Op> = load_ops(&spec, order).collect();
                let b: Vec<Op> = load_ops(&spec, order).collect();
                assert_eq!(a, b, "seed {seed} {order:?}: same seed, different load");
            }
        }
    }
}

#[test]
fn determinism_different_seed_different_ops() {
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let a = tiny(seed, dist);
            let b = WorkloadSpec {
                seed: seed ^ 0x5EED_5EED,
                ..a.clone()
            };
            // scanall has no random choice.
            for w in Workload::ALL
                .into_iter()
                .filter(|&w| w != Workload::ScanAll)
            {
                assert_ne!(
                    ops_of(w, &a),
                    ops_of(w, &b),
                    "seed {seed} vs {} {w} {dist:?}: different seeds, same ops",
                    b.seed
                );
            }
            let la: Vec<Op> = load_ops(&a, LoadOrder::Random).collect();
            let lb: Vec<Op> = load_ops(&b, LoadOrder::Random).collect();
            assert_ne!(la, lb, "seed {seed}: different seeds, same random load");
        }
    }
}

#[test]
fn determinism_same_seed_same_run() {
    for seed in seeds(2) {
        let spec = tiny(seed, ZIPF);
        let once = |label: &str| {
            let ctx = format!("seed {seed} {label}");
            let io = CountingFs::new(Arc::new(SimFs::new()));
            let (db, _) = loaded(Arc::new(io.clone()), &io, &spec, &ctx);
            let r = run(&db, generate(Workload::YcsbA, &spec), &io)
                .unwrap_or_else(|e| panic!("{ctx}: run: {e}"));
            (r.counts, r.io, dump(&db, &ctx))
        };
        assert_eq!(once("first"), once("second"), "seed {seed}: runs differ");
    }
}

// ---------------------------------------------------------------------------
// Counting Fs (criterion 2)

fn p(s: &str) -> PathBuf {
    PathBuf::from(s)
}

#[test]
fn counting_fs_scripted_sequence_exact() {
    let sim = SimFs::new();
    let fs = CountingFs::new(Arc::new(sim.clone()));
    assert_eq!(fs.counts(), IoCounts::default());

    fs.create_dir_all(&p("/s")).unwrap();
    let mut a = fs.create(&p("/s/a")).unwrap();
    a.append(&[1u8; 100]).unwrap();
    a.append(&[2u8; 4096]).unwrap();
    a.append(&[3u8; 1]).unwrap();
    a.sync().unwrap();
    assert_eq!(a.len(), 4197);
    let mut b = fs.create(&p("/s/b")).unwrap();
    b.append(&[4u8; 512]).unwrap();
    b.append(&[5u8; 7]).unwrap();
    drop(b);
    fs.sync_dir(&p("/s")).unwrap();
    fs.rename(&p("/s/b"), &p("/s/c")).unwrap();
    fs.sync_file(&p("/s/c")).unwrap();
    assert!(fs.exists(&p("/s/a")));
    assert_eq!(
        fs.list(&p("/s")).unwrap(),
        vec!["a".to_string(), "c".to_string()]
    );

    let ra = fs.open(&p("/s/a")).unwrap();
    assert_eq!(ra.len(), 4197);
    let mut b10 = [0u8; 10];
    ra.read_exact_at(0, &mut b10).unwrap();
    assert_eq!(b10, [1u8; 10]);
    let mut b4096 = vec![0u8; 4096];
    ra.read_exact_at(100, &mut b4096).unwrap();
    assert_eq!(b4096, vec![2u8; 4096]);
    let mut b1 = [0u8; 1];
    ra.read_exact_at(4196, &mut b1).unwrap();
    assert_eq!(b1, [3u8]);
    let all = fs.read_all(&p("/s/c")).unwrap();
    assert_eq!(all.len(), 519);

    let want = IoCounts {
        read_ops: 4,
        read_bytes: 10 + 4096 + 1 + 519,
        write_ops: 5,
        write_bytes: 100 + 4096 + 1 + 512 + 7,
        syncs: 2,
        dir_syncs: 1,
    };
    assert_eq!(fs.counts(), want);

    // The bytes written are the bytes SimFs holds. Reading the inner file
    // system directly is not counted.
    let held = sim.read_all(&p("/s/a")).unwrap().len() + sim.read_all(&p("/s/c")).unwrap().len();
    assert_eq!(want.write_bytes, held as u64);
    assert_eq!(sim.read_all(&p("/s/a")).unwrap()[..100], [1u8; 100]);
    assert_eq!(fs.counts(), want);

    fs.remove(&p("/s/a")).unwrap();
    assert!(!sim.exists(&p("/s/a")), "remove must reach the inner fs");
    assert_eq!(fs.counts(), want, "remove counts nothing");
}

#[test]
fn counting_fs_counts_zero_length_calls_as_ops() {
    let fs = CountingFs::new(Arc::new(SimFs::new()));
    fs.create_dir_all(&p("/z")).unwrap();
    let mut w = fs.create(&p("/z/f")).unwrap();
    w.append(&[]).unwrap();
    w.append(&[9u8; 3]).unwrap();
    w.flush().unwrap(); // slice 014: appended bytes reach the OS on flush
    let r = fs.open(&p("/z/f")).unwrap();
    r.read_exact_at(3, &mut []).unwrap();
    r.read_exact_at(0, &mut [0u8; 3]).unwrap();
    assert_eq!(
        fs.counts(),
        IoCounts {
            read_ops: 2,
            read_bytes: 3,
            write_ops: 2,
            write_bytes: 3,
            ..IoCounts::default()
        }
    );
}

#[test]
fn counting_fs_failed_calls_count_nothing() {
    let sim = SimFs::new();
    let fs = CountingFs::new(Arc::new(sim.clone()));
    fs.create_dir_all(&p("/e")).unwrap();
    let mut w = fs.create(&p("/e/f")).unwrap();
    w.append(&[7u8; 64]).unwrap();
    let before = fs.counts();
    let r = fs.open(&p("/e/f")).unwrap();
    let err = r.read_exact_at(60, &mut [0u8; 8]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(fs.counts(), before, "a failed read counted");

    sim.cut_power();
    assert!(w.append(&[1u8; 10]).is_err());
    assert!(w.sync().is_err());
    assert!(fs.sync_dir(&p("/e")).is_err());
    assert!(r.read_exact_at(0, &mut [0u8; 4]).is_err());
    assert_eq!(
        fs.counts(),
        before,
        "failed calls after a power cut counted"
    );
}

#[test]
fn counting_fs_clones_share_counters_and_forward_nonce() {
    let sim = SimFs::new();
    let fs = CountingFs::new(Arc::new(sim.clone()));
    let twin = fs.clone();
    twin.create_dir_all(&p("/n")).unwrap();
    let mut w = twin.create(&p("/n/f")).unwrap();
    w.append(&[0u8; 11]).unwrap();
    assert_eq!(fs.counts().write_ops, 1);
    assert_eq!(fs.counts().write_bytes, 11);

    // Nonces come from the shared inner SimFs, whose sequence is
    // deterministic per instance.
    let fresh = SimFs::new();
    assert_eq!(fs.nonce(), fresh.nonce());
    assert_eq!(sim.nonce(), fresh.nonce());
    assert_eq!(twin.nonce(), fresh.nonce());
}

#[test]
fn counting_fs_random_scripts_exact() {
    for seed in seeds(8) {
        let mut rng = SimRng::new(seed);
        let sim = SimFs::new();
        let fs = CountingFs::new(Arc::new(sim.clone()));
        let dir = p("/r");
        fs.create_dir_all(&dir).unwrap();
        let mut writers: Vec<(PathBuf, Box<dyn WritableFile>)> = Vec::new();
        let mut shadow: BTreeMap<PathBuf, Vec<u8>> = BTreeMap::new();
        let mut want = IoCounts::default();
        for step in 0..300 {
            let ctx = format!("seed {seed} step {step}");
            match rng.below(8) {
                0 => {
                    let path = dir.join(format!("f{}", writers.len()));
                    let w = fs
                        .create(&path)
                        .unwrap_or_else(|e| panic!("{ctx}: create: {e}"));
                    shadow.insert(path.clone(), Vec::new());
                    writers.push((path, w));
                }
                1 | 2 if !writers.is_empty() => {
                    let i = rng.below(writers.len() as u64) as usize;
                    let len = rng.below(3000) as usize;
                    let data: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                    let (path, w) = &mut writers[i];
                    w.append(&data)
                        .unwrap_or_else(|e| panic!("{ctx}: append: {e}"));
                    // Slice 014: appended bytes reach the OS on flush.
                    w.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                    shadow.get_mut(&*path).unwrap().extend_from_slice(&data);
                    want.write_ops += 1;
                    want.write_bytes += len as u64;
                }
                3 if !writers.is_empty() => {
                    let i = rng.below(writers.len() as u64) as usize;
                    writers[i]
                        .1
                        .sync()
                        .unwrap_or_else(|e| panic!("{ctx}: sync: {e}"));
                    want.syncs += 1;
                }
                4 | 5 if !shadow.is_empty() => {
                    let i = rng.below(shadow.len() as u64) as usize;
                    let (path, bytes) = shadow.iter().nth(i).unwrap();
                    let f = fs.open(path).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
                    let flen = bytes.len() as u64;
                    assert_eq!(f.len(), flen, "{ctx}: length");
                    let off = rng.below(flen + 1);
                    let len = rng.below(flen - off + 1);
                    let mut buf = vec![0u8; len as usize];
                    f.read_exact_at(off, &mut buf)
                        .unwrap_or_else(|e| panic!("{ctx}: read: {e}"));
                    assert_eq!(
                        buf,
                        bytes[off as usize..(off + len) as usize],
                        "{ctx}: bytes"
                    );
                    want.read_ops += 1;
                    want.read_bytes += len;
                }
                6 if !shadow.is_empty() => {
                    let i = rng.below(shadow.len() as u64) as usize;
                    let (path, bytes) = shadow.iter().nth(i).unwrap();
                    let got = fs
                        .read_all(path)
                        .unwrap_or_else(|e| panic!("{ctx}: read_all: {e}"));
                    assert_eq!(&got, bytes, "{ctx}: read_all bytes");
                    want.read_ops += 1;
                    want.read_bytes += bytes.len() as u64;
                }
                7 => {
                    if !shadow.is_empty() && rng.chance(1, 2) {
                        let i = rng.below(shadow.len() as u64) as usize;
                        let path = shadow.keys().nth(i).unwrap().clone();
                        fs.sync_file(&path)
                            .unwrap_or_else(|e| panic!("{ctx}: sync_file: {e}"));
                        want.syncs += 1;
                    } else {
                        fs.sync_dir(&dir)
                            .unwrap_or_else(|e| panic!("{ctx}: sync_dir: {e}"));
                        want.dir_syncs += 1;
                    }
                }
                _ => {}
            }
            assert_eq!(fs.counts(), want, "{ctx}: counts");
        }
        // Cross-check with what SimFs holds.
        let mut held = 0u64;
        for (path, bytes) in &shadow {
            let got = sim
                .read_all(path)
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            assert_eq!(
                &got,
                bytes,
                "seed {seed}: {} differs in SimFs",
                path.display()
            );
            held += got.len() as u64;
        }
        assert_eq!(
            want.write_bytes, held,
            "seed {seed}: bytes written vs bytes held"
        );
        assert_eq!(
            fs.counts(),
            want,
            "seed {seed}: direct SimFs reads were counted"
        );
    }
}

// ---------------------------------------------------------------------------
// Runner smoke tests (criterion 1)

/// Loads, flushes, runs `w` and checks the runner against the model.
fn smoke(w: Workload) {
    for seed in seeds(2) {
        for dist in [Distribution::Uniform, ZIPF] {
            let ctx = format!("seed {seed} {w} {dist:?}");
            let spec = tiny(seed, dist);
            let io = CountingFs::new(Arc::new(SimFs::new()));
            let (db, mut model) = loaded(Arc::new(io.clone()), &io, &spec, &ctx);

            let ops = ops_of(w, &spec);
            assert_eq!(ops.len() as u64, spec.op_count, "{ctx}: op count");
            let expect = apply_all(&mut model, &ops);
            let before = io.counts();
            let r = run(&db, ops, &io).unwrap_or_else(|e| panic!("{ctx}: run: {e}"));
            let after = io.counts();

            assert_eq!(r.counts, expect, "{ctx}: result counts");
            assert_eq!(
                dump(&db, &ctx),
                model_pairs(&model),
                "{ctx}: store contents"
            );

            // The report's I/O is the delta over the run.
            let delta = IoCounts {
                read_ops: after.read_ops - before.read_ops,
                read_bytes: after.read_bytes - before.read_bytes,
                write_ops: after.write_ops - before.write_ops,
                write_bytes: after.write_bytes - before.write_bytes,
                syncs: after.syncs - before.syncs,
                dir_syncs: after.dir_syncs - before.dir_syncs,
            };
            assert_eq!(r.io, delta, "{ctx}: report io is not the run's delta");
            assert_eq!(
                r.reads_per_query,
                expected_rpq(&r),
                "{ctx}: reads per query"
            );
            assert!(r.latency.p50_ns <= r.latency.p99_ns, "{ctx}: p50 > p99");
            assert!(r.latency.p99_ns <= r.latency.p999_ns, "{ctx}: p99 > p99.9");
            assert!(r.elapsed_ns > 0, "{ctx}: elapsed");

            let reads_tables = matches!(
                w,
                Workload::YcsbA
                    | Workload::YcsbB
                    | Workload::YcsbC
                    | Workload::YcsbE
                    | Workload::YcsbF
                    | Workload::ReadRandom
                    | Workload::ScanAll
            );
            if reads_tables {
                assert!(r.io.read_ops > 0, "{ctx}: reads of flushed data did no I/O");
                assert!(r.reads_per_query > 0.0, "{ctx}: reads per query is 0");
            }
            let read_only = matches!(
                w,
                Workload::YcsbC | Workload::ReadRandom | Workload::ReadMissing | Workload::ScanAll
            );
            if read_only {
                assert_eq!(r.io.write_ops, 0, "{ctx}: a read-only run wrote");
                assert_eq!(r.io.write_bytes, 0, "{ctx}: a read-only run wrote");
            } else {
                assert!(r.io.write_bytes > 0, "{ctx}: puts wrote nothing");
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
                assert!(covered.contains(&w), "{w} has no smoke test");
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
fn smoke_random_load_gives_the_same_store() {
    for seed in seeds(2) {
        let ctx = format!("seed {seed}");
        let spec = tiny(seed, Distribution::Uniform);
        let io = CountingFs::new(Arc::new(SimFs::new()));
        let db = open_db(Arc::new(io.clone()), &ctx);
        let ops: Vec<Op> = load_ops(&spec, LoadOrder::Random).collect();
        let mut model = Model::new();
        let expect = apply_all(&mut model, &ops);
        let r = run(&db, ops, &io).unwrap_or_else(|e| panic!("{ctx}: load: {e}"));
        assert_eq!(r.counts, expect, "{ctx}: counts");
        assert_eq!(
            r.reads_per_query, 0.0,
            "{ctx}: no query, reads per query must be 0"
        );
        assert_eq!(dump(&db, &ctx), model_pairs(&model), "{ctx}: contents");
    }
}

#[test]
fn runner_executes_every_op_kind_by_hand() {
    // A hand-written stream, independent of the generator.
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let db = open_db(Arc::new(io.clone()), "by hand");
    let k = |s: &str| s.as_bytes().to_vec();
    let ops = vec![
        Op::Insert {
            key: k("b"),
            value: k("1"),
        },
        Op::Insert {
            key: k("d"),
            value: k("2"),
        },
        Op::Insert {
            key: vec![0xFF; 24],
            value: vec![],
        },
        Op::Read { key: k("b") },
        Op::Read { key: k("c") },
        Op::Update {
            key: k("d"),
            value: k("3"),
        },
        Op::ReadModifyWrite {
            key: k("a"),
            value: k("4"),
        },
        Op::ReadModifyWrite {
            key: k("b"),
            value: k("5"),
        },
        Op::Scan {
            start: k("b"),
            limit: 2,
        },
        Op::Scan {
            start: k("e"),
            limit: 10,
        },
        Op::Scan {
            start: vec![0xFF; 25],
            limit: 10,
        },
        Op::ScanAll,
    ];
    let r = run(&db, ops, &io).expect("run");
    assert_eq!(
        r.counts,
        OpCounts {
            ops: 12,
            reads: 4,
            read_hits: 2,
            writes: 6,
            scans: 4,
            // From b: b, d. From e: FF..FF. Past every key: none. All: 4.
            scanned_entries: 2 + 1 + 4,
        }
    );
    let want: Vec<(Vec<u8>, Vec<u8>)> = vec![
        (k("a"), k("4")),
        (k("b"), k("5")),
        (k("d"), k("3")),
        (vec![0xFF; 24], vec![]),
    ];
    assert_eq!(dump(&db, "by hand"), want);
}

#[test]
fn runner_empty_stream() {
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let db = open_db(Arc::new(io.clone()), "empty");
    let r = run(&db, Vec::<Op>::new(), &io).expect("run");
    assert_eq!(r.counts, OpCounts::default());
    assert_eq!(r.io, IoCounts::default());
    assert_eq!(r.reads_per_query, 0.0);
}

#[test]
fn scanall_counts_more_entries_than_one_page() {
    // A store larger than any plausible scan page: the runner must page
    // through all of it.
    let spec = WorkloadSpec {
        key_count: 3000,
        value_size: 8,
        op_count: 2,
        ..tiny(7, Distribution::Uniform)
    };
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let (db, model) = loaded(Arc::new(io.clone()), &io, &spec, "scanall 3000");
    let r = run(&db, generate(Workload::ScanAll, &spec), &io).expect("run");
    assert_eq!(r.counts.scans, 2);
    assert_eq!(r.counts.scanned_entries, 2 * model.len() as u64);
}

// ---------------------------------------------------------------------------
// Canary (criterion 3)

/// An `Fs` that reads every block twice: each `read_exact_at` calls the
/// inner file's twice. Everything else is forwarded.
#[derive(Debug)]
struct DoubleReadFs(Arc<dyn Fs>);

#[derive(Debug)]
struct DoubleReadFile(Arc<dyn ReadableFile>);

impl ReadableFile for DoubleReadFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.0.read_exact_at(offset, buf)?;
        self.0.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.0.len()
    }
}

impl Fs for DoubleReadFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.0.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.0.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(DoubleReadFile(self.0.open(path)?)))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.0.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.0.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.0.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.0.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.0.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.0.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.0.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.0.lock(path)
    }
}

/// readrandom over a loaded, flushed store. `double` puts the planted
/// double read between the engine and the counting wrapper.
fn readrandom_report(seed: u64, double: bool) -> (WorkloadSpec, RunReport) {
    let ctx = format!("seed {seed} double {double}");
    let spec = tiny(seed, Distribution::Uniform);
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let fs: Arc<dyn Fs> = if double {
        Arc::new(DoubleReadFs(Arc::new(io.clone())))
    } else {
        Arc::new(io.clone())
    };
    let (db, _) = loaded(fs, &io, &spec, &ctx);
    let r = run(&db, generate(Workload::ReadRandom, &spec), &io)
        .unwrap_or_else(|e| panic!("{ctx}: run: {e}"));
    (spec, r)
}

#[test]
fn canary_double_read_doubles_reads_per_query() {
    for seed in seeds(2) {
        let (_, single) = readrandom_report(seed, false);
        let (_, double) = readrandom_report(seed, true);
        assert_eq!(single.counts, double.counts, "seed {seed}: results differ");
        assert!(
            single.io.read_ops > 0,
            "seed {seed}: no reads reached the counter"
        );
        assert_eq!(
            double.io.read_ops,
            2 * single.io.read_ops,
            "seed {seed}: read ops"
        );
        assert_eq!(
            double.io.read_bytes,
            2 * single.io.read_bytes,
            "seed {seed}: read bytes"
        );
        assert!(single.reads_per_query > 0.0, "seed {seed}");
        assert_eq!(
            double.reads_per_query,
            2.0 * single.reads_per_query,
            "seed {seed}: the planted double read is not reported as doubled reads per query"
        );
    }
}

#[test]
fn canary_double_read_shows_in_the_record() {
    let seed = first_seed();
    let (spec, single) = readrandom_report(seed, false);
    let (_, double) = readrandom_report(seed, true);
    let a = RunRecord::new(Workload::ReadRandom, &spec, &single);
    let b = RunRecord::new(Workload::ReadRandom, &spec, &double);
    assert!(a.reads_per_query > 0.0, "seed {seed}");
    assert_eq!(b.reads_per_query, 2.0 * a.reads_per_query, "seed {seed}");
    assert_eq!(b.read_ops, 2 * a.read_ops, "seed {seed}");
}

// ---------------------------------------------------------------------------
// Histogram

fn within(got: u64, want: u64, rel: f64) -> bool {
    (got as f64 - want as f64).abs() <= rel * want as f64 + 1.0
}

#[test]
fn histogram_empty_reports_zero() {
    let h = LatencyHistogram::new();
    assert!(h.is_empty());
    assert_eq!(h.len(), 0);
    for q in [0.0, 0.5, 0.99, 0.999, 1.0] {
        assert_eq!(h.value_at_quantile(q), 0, "q {q}");
    }
    let s = h.summary();
    assert_eq!((s.p50_ns, s.p99_ns, s.p999_ns), (0, 0, 0));
}

#[test]
fn histogram_percentiles_of_a_known_set() {
    let mut h = LatencyHistogram::new();
    // 1..=10,000 in a scrambled but fixed order.
    let mut rng = SimRng::new(42);
    let mut vals: Vec<u64> = (1..=10_000).collect();
    for i in (1..vals.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        vals.swap(i, j);
    }
    for v in vals {
        h.record(v);
    }
    assert_eq!(h.len(), 10_000);
    let s = h.summary();
    assert!(within(s.p50_ns, 5_000, 0.01), "p50 {}", s.p50_ns);
    assert!(within(s.p99_ns, 9_900, 0.01), "p99 {}", s.p99_ns);
    assert!(within(s.p999_ns, 9_990, 0.01), "p99.9 {}", s.p999_ns);
    assert_eq!(s.p50_ns, h.value_at_quantile(0.5));
    assert_eq!(s.p99_ns, h.value_at_quantile(0.99));
    assert_eq!(s.p999_ns, h.value_at_quantile(0.999));
    assert!(within(h.value_at_quantile(1.0), 10_000, 0.01));
}

#[test]
fn histogram_tail_and_range() {
    // 9,995 fast ops and 5 slow ones: p50, p99 and p99.9 are fast; only
    // the maximum sees the slow ones.
    let mut h = LatencyHistogram::new();
    for _ in 0..9_995 {
        h.record(1_000);
    }
    for _ in 0..5 {
        h.record(3_600_000_000_000); // one hour
    }
    let s = h.summary();
    assert!(within(s.p50_ns, 1_000, 0.01), "p50 {}", s.p50_ns);
    assert!(within(s.p99_ns, 1_000, 0.01), "p99 {}", s.p99_ns);
    assert!(within(s.p999_ns, 1_000, 0.01), "p99.9 {}", s.p999_ns);
    assert!(
        within(h.value_at_quantile(1.0), 3_600_000_000_000, 0.01),
        "max {}",
        h.value_at_quantile(1.0)
    );

    let mut one = LatencyHistogram::new();
    one.record(0);
    assert_eq!(one.value_at_quantile(0.5), 0);
    let mut one = LatencyHistogram::new();
    one.record(777);
    for q in [0.0, 0.5, 0.999, 1.0] {
        assert!(within(one.value_at_quantile(q), 777, 0.01), "q {q}");
    }
}

// ---------------------------------------------------------------------------
// Process metrics

#[test]
fn peak_rss_is_in_bytes() {
    const MIB: u64 = 1 << 20;
    let mut v = vec![0u8; 64 << 20];
    for i in (0..v.len()).step_by(4096) {
        v[i] = i as u8;
    }
    std::hint::black_box(&v);
    let rss = process::peak_rss_bytes();
    assert!(rss >= 64 * MIB, "peak RSS {rss} after touching 64 MiB");
    assert!(rss < 16 << 30, "peak RSS {rss}: not in bytes?");
    let fp = process::peak_phys_footprint_bytes();
    if cfg!(target_os = "macos") {
        let fp = fp.expect("macOS has proc_pid_rusage");
        assert!(fp >= 64 * MIB, "peak footprint {fp} after touching 64 MiB");
        assert!(fp < 16 << 30, "peak footprint {fp}: not in bytes?");
    }
    drop(v);
}

#[test]
fn cpu_time_advances_with_work() {
    let t0 = process::cpu_time_ns();
    let mut x = 0u64;
    for i in 0..30_000_000u64 {
        x = std::hint::black_box(x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i));
    }
    std::hint::black_box(x);
    let t1 = process::cpu_time_ns();
    assert!(t1 > t0, "cpu time did not advance: {t0} -> {t1}");
}

// ---------------------------------------------------------------------------
// Record (JSON line) and table

fn sample_record() -> RunRecord {
    RunRecord {
        engine: "gluon-m0".into(),
        io_mode: "buffered".into(),
        workload: "ycsb-e".into(),
        seed: u64::MAX,
        key_count: 1_000_000,
        key_size: 24,
        value_size: 100,
        op_count: 500_000,
        distribution: "zipf".into(),
        zipf_theta: Some(0.99),
        threads: 1,
        dir: "/Volumes/gluon-ram/bench \"q\"".into(),
        ops: 500_000,
        elapsed_ns: 1_234_567_890,
        ops_per_sec: 405_000.123_456_789,
        p50_ns: 1_500,
        p99_ns: 42_000,
        p999_ns: 250_000,
        read_ops: 1_234_567,
        read_bytes: 5_056_786_432,
        write_ops: 7,
        write_bytes: 0,
        reads_per_query: 1.0 / 3.0,
        peak_rss_bytes: 3 << 30,
        peak_phys_footprint_bytes: Some(2_987_654_321),
        cpu_ns_per_op: 0.1 + 0.2,
    }
}

#[test]
fn record_round_trips() {
    let a = sample_record();
    let line = a.to_json_line();
    assert!(
        !line.contains('\n') && !line.contains('\r'),
        "not one line: {line}"
    );
    assert_eq!(RunRecord::from_json_line(&line), Ok(a.clone()));

    let b = RunRecord {
        distribution: "uniform".into(),
        zipf_theta: None,
        peak_phys_footprint_bytes: None,
        reads_per_query: 0.0,
        ..a
    };
    let line = b.to_json_line();
    assert_eq!(RunRecord::from_json_line(&line), Ok(b));

    for bad in ["", "{", "[]", "{\"engine\":\"gluon-m0\"}", "null"] {
        assert!(RunRecord::from_json_line(bad).is_err(), "{bad:?} parsed");
    }
}

#[test]
fn record_has_the_documented_fields() {
    let line = sample_record().to_json_line();
    let v: serde_json::Value = serde_json::from_str(&line).expect("valid JSON");
    let obj = v.as_object().expect("a JSON object");
    let field = |name: &str| {
        obj.get(name)
            .unwrap_or_else(|| panic!("field {name} missing from {line}"))
    };
    for name in ["engine", "io_mode", "workload", "distribution", "dir"] {
        assert!(field(name).is_string(), "{name} is not a string");
    }
    for name in [
        "seed",
        "key_count",
        "key_size",
        "value_size",
        "op_count",
        "threads",
        "ops",
        "elapsed_ns",
        "p50_ns",
        "p99_ns",
        "p999_ns",
        "read_ops",
        "read_bytes",
        "write_ops",
        "write_bytes",
        "peak_rss_bytes",
    ] {
        assert!(field(name).is_u64(), "{name} is not an unsigned integer");
    }
    for name in ["ops_per_sec", "reads_per_query", "cpu_ns_per_op"] {
        assert!(field(name).is_number(), "{name} is not a number");
    }
    for name in ["zipf_theta", "peak_phys_footprint_bytes"] {
        assert!(field(name).is_number(), "{name} is not a number");
    }
    assert_eq!(field("seed").as_u64(), Some(u64::MAX));
    assert_eq!(field("workload").as_str(), Some("ycsb-e"));
    assert_eq!(field("io_mode").as_str(), Some("buffered"));

    let none = RunRecord {
        zipf_theta: None,
        peak_phys_footprint_bytes: None,
        ..sample_record()
    };
    let v: serde_json::Value = serde_json::from_str(&none.to_json_line()).expect("valid JSON");
    assert!(v["zipf_theta"].is_null(), "absent theta is not null");
    assert!(
        v["peak_phys_footprint_bytes"].is_null(),
        "absent footprint is not null"
    );
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn record_from_a_run_report() {
    let seed = first_seed();
    let spec = tiny(seed, ZIPF);
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let (db, _) = loaded(Arc::new(io.clone()), &io, &spec, "record");
    let r = run(&db, generate(Workload::YcsbB, &spec), &io).expect("run");
    let rec = RunRecord::new(Workload::YcsbB, &spec, &r);

    assert_eq!(rec.engine, "gluon-m0");
    assert_eq!(rec.io_mode, "buffered");
    assert_eq!(rec.workload, "ycsb-b");
    assert_eq!(rec.seed, spec.seed);
    assert_eq!(rec.key_count, spec.key_count);
    assert_eq!(rec.key_size, spec.key_size as u64);
    assert_eq!(rec.value_size, spec.value_size as u64);
    assert_eq!(rec.op_count, spec.op_count);
    assert_eq!(rec.distribution, "zipf");
    assert_eq!(rec.zipf_theta, Some(0.99));
    assert_eq!(rec.threads, 1);
    assert_eq!(rec.ops, r.counts.ops);
    assert_eq!(rec.elapsed_ns, r.elapsed_ns);
    assert_eq!(
        (rec.p50_ns, rec.p99_ns, rec.p999_ns),
        (r.latency.p50_ns, r.latency.p99_ns, r.latency.p999_ns)
    );
    assert_eq!(
        (rec.read_ops, rec.read_bytes, rec.write_ops, rec.write_bytes),
        (
            r.io.read_ops,
            r.io.read_bytes,
            r.io.write_ops,
            r.io.write_bytes
        )
    );
    assert_eq!(rec.reads_per_query, r.reads_per_query);
    assert!(close(
        rec.ops_per_sec,
        r.counts.ops as f64 * 1e9 / r.elapsed_ns as f64
    ));
    assert!(close(
        rec.cpu_ns_per_op,
        r.cpu_ns as f64 / r.counts.ops as f64
    ));
    assert!(rec.peak_rss_bytes > 0);
    if cfg!(target_os = "macos") {
        assert!(rec.peak_phys_footprint_bytes.is_some());
    }

    let uniform = WorkloadSpec {
        distribution: Distribution::Uniform,
        ..spec
    };
    let rec = RunRecord::new(Workload::YcsbB, &uniform, &r);
    assert_eq!(rec.distribution, "uniform");
    assert_eq!(rec.zipf_theta, None);
}

#[test]
fn table_has_a_header_and_a_row_per_record() {
    let a = sample_record();
    let b = RunRecord {
        workload: "readmissing".into(),
        ..sample_record()
    };
    let t = format_table(&[a, b]);
    let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines.len() >= 3, "header plus two rows:\n{t}");
    assert!(t.contains("ycsb-e") && t.contains("readmissing"), "{t}");
}

// ---------------------------------------------------------------------------
// Binary

fn bench_bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench")
}

#[test]
fn binary_help_names_the_subcommands() {
    let out = bench_bin(&["--help"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "--help failed: {text}");
    for sub in ["load", "run", "report"] {
        assert!(text.contains(sub), "--help does not mention {sub}: {text}");
    }
}

#[test]
fn binary_rejects_an_unknown_workload_without_panicking() {
    let out = bench_bin(&["run", "no-such-workload"]);
    assert!(!out.status.success(), "an unknown workload succeeded");
    assert_ne!(out.status.code(), Some(101), "the binary panicked");
}

// ---------------------------------------------------------------------------
// Slice 050 (G): the meta line's `table_cache` object

/// Slice 050, acceptance 8: a Gluon `run` records `Db::table_cache_stats`
/// before and after the timed phase in the meta line's `table_cache`
/// object (`before`, `after`: every `TableCacheStats` field by its name),
/// and derives `full_loads_per_op`, `region_bytes_per_op` and
/// `meta_page_reads_per_op` from the two over the timed ops.
///
/// The shape (where the derived fields live) is this test's reading of
/// the spec: in the `table_cache` object, beside `before` and `after`.
#[test]
fn meta_line_records_the_table_cache_object() {
    let root = env::temp_dir().join(format!("gluon-harness-050-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let dir = root.join("data");
    let dir = dir.to_str().unwrap();
    let load = root.join("load.jsonl");
    let out = root.join("run.jsonl");
    let run = |args: &[&str]| {
        let r = bench_bin(args);
        assert!(
            r.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    };
    run(&[
        "load",
        "--dir",
        dir,
        "--keys",
        "20000",
        "--value-size",
        "100",
        "--settle",
        "compact",
        "--out",
        load.to_str().unwrap(),
    ]);
    const OPS: u64 = 4000;
    run(&[
        "run",
        "readrandom",
        "--dir",
        dir,
        "--ops",
        "4000",
        "--dist",
        "uniform",
        "--warmup-pct",
        "0",
        "--out",
        out.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(&out).unwrap();
    let _ = std::fs::remove_dir_all(&root);
    let meta: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["kind"] == "meta")
        .collect();
    assert_eq!(meta.len(), 1, "{text}");
    let tc = &meta[0]["table_cache"];
    assert!(
        tc.is_object(),
        "no table_cache object in the meta line: {}",
        meta[0]
    );
    let counters = [
        "opened",
        "evicted",
        "full_loads",
        "region_bytes",
        "shell_loads",
        "promotions",
        "demotions",
        "shell_evictions",
        "meta_page_reads",
        "meta_page_hits",
    ];
    let gauges = ["open", "pinned", "full", "shells"];
    let field = |side: &str, f: &str| {
        tc[side][f]
            .as_u64()
            .unwrap_or_else(|| panic!("table_cache.{side}.{f} missing: {tc}"))
    };
    for f in counters {
        assert!(
            field("after", f) >= field("before", f),
            "table_cache.{f} fell: {tc}"
        );
    }
    for side in ["before", "after"] {
        for f in gauges {
            field(side, f);
        }
        assert_eq!(
            field(side, "full") + field(side, "shells"),
            field(side, "open"),
            "table_cache.{side}: full + shells is not open: {tc}"
        );
    }
    for (derived, f) in [
        ("full_loads_per_op", "full_loads"),
        ("region_bytes_per_op", "region_bytes"),
        ("meta_page_reads_per_op", "meta_page_reads"),
    ] {
        let got = tc[derived]
            .as_f64()
            .unwrap_or_else(|| panic!("table_cache.{derived} missing: {tc}"));
        let want = (field("after", f) - field("before", f)) as f64 / OPS as f64;
        assert!(
            (got - want).abs() <= 1e-9 * want.max(1.0),
            "table_cache.{derived} = {got}, want {want}: {tc}"
        );
    }
    // 20,000 keys fit the default share: every table Full, nothing paged.
    assert_eq!(field("after", "shells"), 0, "{tc}");
    assert_eq!(
        field("after", "full_loads") - field("before", "full_loads"),
        0,
        "{tc}"
    );
}
