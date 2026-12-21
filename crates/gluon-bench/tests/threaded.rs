//! Slice 007, requirement 5 and acceptance criterion 5: red tests for the
//! multi-threaded runner, reader scaling, and the profile seams of
//! `scripts/profile` (top frames by self time, lock waits).
//!
//! - Criterion 5: the threaded runner, at a tiny size under `StdFs` in a
//!   temporary directory, gives the same final state (equal to a
//!   `BTreeMap` model) with N = 1, 2 and 4 readers plus 1 writer
//!   (`threaded_final_state_*`), and reports one throughput row per N
//!   (`threaded_one_row_per_reader_count`).
//! - Scaling efficiency from given inputs (`scaling_*`).
//! - Folded-stack parsing, top frames, lock waits, and corrupt profiles
//!   giving `Err`, never a panic (`profile_*`).
//!
//! Seeds: `GLUON_BENCH_SEEDS=n` (default 2; 8 for the profile fuzz),
//! `GLUON_BENCH_SEED=n` replays one. Every failure message names its seed.
//! The reader counts 1, 2 and 4 are test inputs, not tuning: the runner
//! takes any count.

use std::collections::BTreeMap;
use std::env;
use std::fs as stdfs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_bench::counting_fs::{CountingFs, IoCounts};
use gluon_bench::histogram::LatencySummary;
use gluon_bench::profile::{
    FoldedStack, MUTEX_WAIT, RWLOCK_WAIT, lock_wait, parse_folded, top_self_frames,
};
use gluon_bench::runner::{OpCounts, run};
use gluon_bench::threaded::{
    ScalingRow, ThreadedReport, Threads, format_scaling, run_threaded, scaling_efficiency,
    scaling_rows, split_ops,
};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, load_ops,
};
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, Error, Options};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

const ZIPF: Distribution = Distribution::Zipf { theta: 0.99 };
/// Reader counts of criterion 5.
const READERS: [usize; 3] = [1, 2, 4];

// The runner shares one `Db` between threads.
const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<Db>();
};

// ---------------------------------------------------------------------------
// Helpers

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_BENCH_SEED") {
        return vec![s.parse().expect("GLUON_BENCH_SEED must be a u64")];
    }
    let n = env::var("GLUON_BENCH_SEEDS")
        .map(|s| s.parse().expect("GLUON_BENCH_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).map(|i| 0x7EAD_0000 + i).collect()
}

fn first_seed() -> u64 {
    seeds(1).first().copied().unwrap_or(0x7EAD_0000)
}

/// Sizes for a real file system, where every flush pays real syncs: a
/// load flushes about once, and a run's writes flush once or twice, while
/// small blocks still give each lookup a block read.
fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 12 << 10;
        o.wal_segment_bytes = 64 << 10;
        o.block_bytes = 256;
        o.table_bytes = 64 << 10;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 256 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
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

/// A fresh directory under the system temp dir, removed on drop.
#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!(
            "gluon-bench-threaded-{}-{tag}-{n}",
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

fn apply_writes(model: &mut Model, ops: &[Op]) {
    for op in ops {
        match op {
            Op::Insert { key, value }
            | Op::Update { key, value }
            | Op::ReadModifyWrite { key, value } => {
                model.insert(key.clone(), value.clone());
            }
            other => panic!("not a write: {other:?}"),
        }
    }
}

fn dump(db: &Db, ctx: &str) -> Pairs {
    db.scan(&[], None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"))
}

fn pairs(model: &Model) -> Pairs {
    model.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// A store under `StdFs` in `dir`, loaded with `spec`'s keys and flushed.
fn loaded(dir: &Path, spec: &WorkloadSpec, ctx: &str) -> (Db, CountingFs, Model) {
    let io = CountingFs::new(Arc::new(StdFs));
    let fs: Arc<dyn Fs> = Arc::new(io.clone());
    let db = Db::open(fs, &dir.join("db"), small()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let load: Vec<Op> = load_ops(spec, LoadOrder::Sequential).collect();
    let mut model = Model::new();
    apply_writes(&mut model, &load);
    run(&db, load, &io).unwrap_or_else(|e| panic!("{ctx}: load: {e}"));
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    (db, io, model)
}

/// Round-robin shares of `len` ops over `n` readers.
fn shares(len: usize, n: usize) -> Vec<u64> {
    (0..n).map(|r| (r..len).step_by(n).count() as u64).collect()
}

fn count_kind(ops: &[Op], f: impl Fn(&Op) -> bool) -> u64 {
    ops.iter().filter(|op| f(op)).count() as u64
}

/// The read and write streams of one criterion-5 case.
struct Case {
    name: String,
    spec: WorkloadSpec,
    reads: Vec<Op>,
    writes: Vec<Op>,
}

/// readrandom, YCSB B, C and E, as requirement 5 lists them. B and E bring
/// their own writes; readrandom and C get `fillrandom` as the writer's
/// stream, or no writer at all (`with_writer = false`).
fn cases(seed: u64, with_writer: bool) -> Vec<Case> {
    let mut out = Vec::new();
    for w in [
        Workload::ReadRandom,
        Workload::YcsbB,
        Workload::YcsbC,
        Workload::YcsbE,
    ] {
        let spec = tiny(seed, ZIPF);
        let (reads, mut writes) = split_ops(generate(w, &spec));
        let own_writes = !writes.is_empty();
        if !with_writer && own_writes {
            continue;
        }
        if with_writer && !own_writes {
            writes = generate(Workload::FillRandom, &spec).collect();
        }
        out.push(Case {
            name: format!("seed {seed} {w} writer {with_writer}"),
            spec,
            reads,
            writes,
        });
    }
    out
}

/// Runs `case` with `n` readers and `m` writers on a fresh store, checks
/// the report against the streams and the final state against the model,
/// and returns the report and the final state.
fn run_case(case: &Case, n: usize, m: usize) -> (ThreadedReport, Pairs) {
    let ctx = format!("{} readers {n} writers {m}", case.name);
    let tmp = TempDir::new("case");
    let (db, io, mut model) = loaded(&tmp.0, &case.spec, &ctx);
    let r = run_threaded(
        &db,
        case.reads.clone(),
        case.writes.clone(),
        Threads {
            readers: n,
            writers: m,
        },
        &io,
    )
    .unwrap_or_else(|e| panic!("{ctx}: run: {e}"));

    assert_eq!(r.readers, n, "{ctx}: readers");
    assert_eq!(r.writers, m, "{ctx}: writers");
    assert_eq!(
        r.reader_ops,
        shares(case.reads.len(), n),
        "{ctx}: reader shares"
    );
    assert_eq!(r.writer_ops.len(), m, "{ctx}: writer entries");
    assert_eq!(
        r.writer_ops.iter().sum::<u64>(),
        case.writes.len() as u64,
        "{ctx}: writer ops"
    );

    let reads = &case.reads;
    let point = count_kind(reads, |op| matches!(op, Op::Read { .. }));
    let scans = count_kind(reads, |op| matches!(op, Op::Scan { .. } | Op::ScanAll));
    assert_eq!(r.read_counts.ops, reads.len() as u64, "{ctx}: read ops");
    assert_eq!(r.read_counts.reads, point, "{ctx}: point reads");
    // Every read names a loaded key and nothing deletes, so all hit.
    assert_eq!(r.read_counts.read_hits, point, "{ctx}: read hits");
    assert_eq!(r.read_counts.scans, scans, "{ctx}: scans");
    assert_eq!(r.read_counts.writes, 0, "{ctx}: readers wrote");
    assert_eq!(
        r.write_counts.ops,
        case.writes.len() as u64,
        "{ctx}: write ops"
    );
    assert_eq!(
        r.write_counts.writes,
        case.writes.len() as u64,
        "{ctx}: puts"
    );
    assert_eq!(r.write_counts.scans, 0, "{ctx}: writers scanned");

    assert!(r.elapsed_ns > 0, "{ctx}: elapsed");
    let want_rps = r.read_counts.ops as f64 * 1e9 / r.elapsed_ns as f64;
    assert!(
        close(r.read_ops_per_sec, want_rps),
        "{ctx}: read throughput"
    );
    let want_wps = r.write_counts.ops as f64 * 1e9 / r.elapsed_ns as f64;
    assert!(
        close(r.write_ops_per_sec, want_wps),
        "{ctx}: write throughput"
    );
    let lat = r.read_latency;
    assert!(
        lat.p50_ns <= lat.p99_ns && lat.p99_ns <= lat.p999_ns,
        "{ctx}: {lat:?}"
    );
    if case.writes.is_empty() {
        assert_eq!(r.io.write_ops, 0, "{ctx}: a read-only run wrote");
    }

    apply_writes(&mut model, &case.writes);
    let state = dump(&db, &ctx);
    assert_eq!(
        state,
        pairs(&model),
        "{ctx}: final state differs from the model"
    );
    (r, state)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

// ---------------------------------------------------------------------------
// split_ops

#[test]
fn split_ops_partitions_by_kind_in_order() {
    let k = |s: &str| s.as_bytes().to_vec();
    let ops = vec![
        Op::Read { key: k("a") },
        Op::Insert {
            key: k("b"),
            value: k("1"),
        },
        Op::Scan {
            start: k("c"),
            limit: 3,
        },
        Op::Update {
            key: k("d"),
            value: k("2"),
        },
        Op::ScanAll,
        Op::ReadModifyWrite {
            key: k("e"),
            value: k("3"),
        },
        Op::Read { key: k("f") },
    ];
    let (reads, writes) = split_ops(ops.clone());
    assert_eq!(
        reads,
        vec![
            ops[0].clone(),
            ops[2].clone(),
            ops[4].clone(),
            ops[6].clone()
        ]
    );
    assert_eq!(writes, vec![ops[1].clone(), ops[3].clone(), ops[5].clone()]);
    let (r, w) = split_ops(Vec::new());
    assert!(r.is_empty() && w.is_empty());
}

// ---------------------------------------------------------------------------
// Criterion 5: the same final state for every reader count

#[test]
fn threaded_final_state_matches_across_reader_counts_with_one_writer() {
    for seed in seeds(2) {
        for case in cases(seed, true) {
            let states: Vec<Pairs> = READERS.iter().map(|&n| run_case(&case, n, 1).1).collect();
            for (i, s) in states.iter().enumerate().skip(1) {
                assert_eq!(
                    s, &states[0],
                    "{}: state with {} readers differs from 1 reader",
                    case.name, READERS[i]
                );
            }
        }
    }
}

#[test]
fn threaded_final_state_read_only() {
    for seed in seeds(2) {
        for case in cases(seed, false) {
            for n in READERS {
                let (r, _) = run_case(&case, n, 0);
                assert!(r.writer_ops.is_empty(), "{}: writer entries", case.name);
                assert_eq!(r.write_counts, OpCounts::default(), "{}", case.name);
                assert_eq!(r.write_ops_per_sec, 0.0, "{}", case.name);
            }
        }
    }
}

#[test]
fn threaded_two_writers_keep_each_keys_order() {
    // fillrandom repeats keys, so a writer split that reorders one key's
    // writes leaves a different final value.
    for seed in seeds(2) {
        let spec = WorkloadSpec {
            key_count: 40,
            op_count: 400,
            ..tiny(seed, ZIPF)
        };
        let (reads, _) = split_ops(generate(Workload::YcsbC, &spec));
        let writes: Vec<Op> = generate(Workload::FillRandom, &spec).collect();
        let case = Case {
            name: format!("seed {seed} two writers"),
            spec,
            reads,
            writes,
        };
        for (n, m) in [(1, 2), (2, 2), (4, 3)] {
            run_case(&case, n, m);
        }
    }
}

#[test]
fn threaded_rejects_bad_arguments() {
    let seed = first_seed();
    let spec = tiny(seed, Distribution::Uniform);
    let k = |s: &str| s.as_bytes().to_vec();
    let read = Op::Read { key: k("r") };
    let write = Op::Insert {
        key: k("w"),
        value: k("v"),
    };
    let bad: Vec<(&str, Vec<Op>, Vec<Op>, Threads)> = vec![
        (
            "write among reads",
            vec![read.clone(), write.clone()],
            vec![],
            Threads {
                readers: 1,
                writers: 1,
            },
        ),
        (
            "read among writes",
            vec![],
            vec![write.clone(), read.clone()],
            Threads {
                readers: 1,
                writers: 1,
            },
        ),
        (
            "scan among writes",
            vec![],
            vec![Op::ScanAll],
            Threads {
                readers: 1,
                writers: 1,
            },
        ),
        (
            "no reader for reads",
            vec![read.clone()],
            vec![],
            Threads {
                readers: 0,
                writers: 1,
            },
        ),
        (
            "no writer for writes",
            vec![],
            vec![write.clone()],
            Threads {
                readers: 1,
                writers: 0,
            },
        ),
    ];
    for (what, reads, writes, threads) in bad {
        let ctx = format!("seed {seed} {what}");
        let tmp = TempDir::new("bad");
        let (db, io, model) = loaded(&tmp.0, &spec, &ctx);
        let before = io.counts();
        match run_threaded(&db, reads, writes, threads, &io) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("{ctx}: want InvalidArgument, got {other:?}"),
        }
        assert_eq!(
            dump(&db, &ctx),
            pairs(&model),
            "{ctx}: something was executed"
        );
        assert_eq!(
            io.counts().write_ops,
            before.write_ops,
            "{ctx}: something was written"
        );
    }
}

// ---------------------------------------------------------------------------
// Criterion 5: one throughput row per reader count

#[test]
fn threaded_one_row_per_reader_count() {
    let seed = first_seed();
    for case in cases(seed, true) {
        let reports: Vec<ThreadedReport> =
            READERS.iter().map(|&n| run_case(&case, n, 1).0).collect();
        let rows = scaling_rows(&reports);
        assert_eq!(rows.len(), READERS.len(), "{}: one row per N", case.name);
        let base = reports[0].read_ops_per_sec;
        for ((row, rep), n) in rows.iter().zip(&reports).zip(READERS) {
            assert_eq!(row.readers, n, "{}", case.name);
            assert_eq!(row.writers, 1, "{}", case.name);
            assert_eq!(row.read_ops_per_sec, rep.read_ops_per_sec, "{}", case.name);
            assert_eq!(
                row.efficiency,
                scaling_efficiency(rep.read_ops_per_sec, n, base),
                "{}: efficiency at {n}",
                case.name
            );
        }
        assert_eq!(rows[0].efficiency, Some(1.0), "{}", case.name);
        let table = format_scaling(&rows);
        let lines = table.lines().filter(|l| !l.trim().is_empty()).count();
        assert!(
            lines > READERS.len(),
            "{}: header plus a row per N:\n{table}",
            case.name
        );
    }
}

// ---------------------------------------------------------------------------
// Scaling efficiency from given inputs

#[test]
fn scaling_efficiency_from_given_inputs() {
    assert_eq!(scaling_efficiency(100.0, 1, 100.0), Some(1.0));
    assert_eq!(scaling_efficiency(50.0, 1, 100.0), Some(0.5));
    assert_eq!(scaling_efficiency(200.0, 2, 100.0), Some(1.0));
    assert_eq!(scaling_efficiency(150.0, 2, 100.0), Some(0.75));
    assert_eq!(scaling_efficiency(300.0, 4, 100.0), Some(0.75));
    assert_eq!(scaling_efficiency(400.0, 4, 100.0), Some(1.0));
    assert_eq!(scaling_efficiency(1000.0, 8, 125.0), Some(1.0));
    assert_eq!(scaling_efficiency(0.0, 4, 100.0), Some(0.0));
    // Superlinear scaling is reported as it is, not clamped.
    assert_eq!(scaling_efficiency(500.0, 4, 100.0), Some(1.25));
    // No baseline or no threads: no efficiency.
    assert_eq!(scaling_efficiency(100.0, 0, 100.0), None);
    assert_eq!(scaling_efficiency(100.0, 2, 0.0), None);
    assert_eq!(scaling_efficiency(100.0, 2, -1.0), None);
    assert_eq!(scaling_efficiency(100.0, 2, f64::NAN), None);
    assert_eq!(scaling_efficiency(100.0, 2, f64::INFINITY), None);
}

fn report(readers: usize, writers: usize, rps: f64) -> ThreadedReport {
    ThreadedReport {
        readers,
        writers,
        reader_ops: vec![0; readers],
        writer_ops: vec![0; writers],
        read_counts: OpCounts::default(),
        write_counts: OpCounts::default(),
        io: IoCounts::default(),
        elapsed_ns: 1,
        read_ops_per_sec: rps,
        write_ops_per_sec: 0.0,
        read_latency: LatencySummary::default(),
    }
}

#[test]
fn scaling_rows_from_given_reports() {
    // Two writer groups, given out of order, and a group with no 1-reader
    // baseline.
    let reports = [
        report(2, 0, 180.0),
        report(1, 0, 100.0),
        report(4, 0, 300.0),
        report(8, 0, 400.0),
        report(4, 1, 160.0),
        report(1, 1, 80.0),
        report(2, 2, 50.0),
    ];
    let rows = scaling_rows(&reports);
    let want = vec![
        ScalingRow {
            readers: 2,
            writers: 0,
            read_ops_per_sec: 180.0,
            efficiency: Some(0.9),
        },
        ScalingRow {
            readers: 1,
            writers: 0,
            read_ops_per_sec: 100.0,
            efficiency: Some(1.0),
        },
        ScalingRow {
            readers: 4,
            writers: 0,
            read_ops_per_sec: 300.0,
            efficiency: Some(0.75),
        },
        ScalingRow {
            readers: 8,
            writers: 0,
            read_ops_per_sec: 400.0,
            efficiency: Some(0.5),
        },
        ScalingRow {
            readers: 4,
            writers: 1,
            read_ops_per_sec: 160.0,
            efficiency: Some(0.5),
        },
        ScalingRow {
            readers: 1,
            writers: 1,
            read_ops_per_sec: 80.0,
            efficiency: Some(1.0),
        },
        ScalingRow {
            readers: 2,
            writers: 2,
            read_ops_per_sec: 50.0,
            efficiency: None,
        },
    ];
    assert_eq!(rows, want);
    assert!(scaling_rows(&[]).is_empty());
}

// ---------------------------------------------------------------------------
// Profiles: folded stacks

const PROFILE: &str = "\
main;run;Db::get;Table::read_block;read 40
main;run;Db::get;Table::read_block;xxh3_64 25
main;run;Db::get;<gluon_storage::memtable::Memtable as core::fmt::Debug>::fmt 5

main;run;Db::put;Wal::append;write 10
main;run;Db::get;Table::read_block;read 20
main;run;Db::put;pthread_mutex_lock;__psynch_mutexwait 30
main;run;Db::get;RwLock::read;pthread_rwlock_rdlock 12
main;run;Db::put;pthread_rwlock_wrlock;pthread_mutex_lock 8
main;run 0
";

fn stack(frames: &[&str], samples: u64) -> FoldedStack {
    FoldedStack {
        frames: frames.iter().map(|s| s.to_string()).collect(),
        samples,
    }
}

#[test]
fn profile_parses_folded_stacks() {
    let got = parse_folded(PROFILE).expect("parse");
    assert_eq!(got.len(), 9, "blank lines are skipped");
    assert_eq!(
        got[0],
        stack(&["main", "run", "Db::get", "Table::read_block", "read"], 40)
    );
    assert_eq!(
        got[2],
        stack(
            &[
                "main",
                "run",
                "Db::get",
                "<gluon_storage::memtable::Memtable as core::fmt::Debug>::fmt"
            ],
            5
        ),
        "a frame name with spaces"
    );
    assert_eq!(got[8], stack(&["main", "run"], 0));
    assert_eq!(parse_folded("").expect("empty"), Vec::<FoldedStack>::new());
    assert_eq!(
        parse_folded("\n\n").expect("blank"),
        Vec::<FoldedStack>::new()
    );
    assert_eq!(
        parse_folded("solo 7").expect("one frame"),
        vec![stack(&["solo"], 7)]
    );
    // A trailing carriage return (a file written on Windows) is not part
    // of the count.
    assert_eq!(
        parse_folded("a;b 3\r\n").expect("crlf"),
        vec![stack(&["a", "b"], 3)]
    );
}

#[test]
fn profile_rejects_malformed_lines() {
    for bad in [
        "main;run",
        "main;run ",
        "main;run x",
        "main;run -3",
        "main;run 1.5",
        "main;run 18446744073709551616",
        " 5",
        "5",
        "ok 1\nbroken\n",
    ] {
        assert!(parse_folded(bad).is_err(), "{bad:?} parsed");
        assert!(top_self_frames(bad, 5).is_err(), "{bad:?}: top frames");
        assert!(lock_wait(bad, 1000, 10).is_err(), "{bad:?}: lock wait");
    }
    // Totals that overflow u64.
    let max = format!("a {m}\nb {m}\n", m = u64::MAX);
    assert!(parse_folded(&max).is_ok(), "each line alone is valid");
    assert!(top_self_frames(&max, 5).is_err(), "total overflow");
    assert!(lock_wait(&max, 1, 1).is_err(), "total overflow");
}

#[test]
fn profile_top_self_frames() {
    let top = top_self_frames(PROFILE, 5).expect("top");
    let total = 40 + 25 + 5 + 10 + 20 + 30 + 12 + 8;
    let names: Vec<&str> = top.iter().map(|f| f.frame.as_str()).collect();
    // Self samples: read 40 + 20 = 60, __psynch_mutexwait 30, xxh3_64 25,
    // pthread_rwlock_rdlock 12, write 10, pthread_mutex_lock 8, the Debug
    // frame 5, and run 0.
    assert_eq!(
        names,
        vec![
            "read",
            "__psynch_mutexwait",
            "xxh3_64",
            "pthread_rwlock_rdlock",
            "write"
        ]
    );
    let samples: Vec<u64> = top.iter().map(|f| f.self_samples).collect();
    assert_eq!(samples, vec![60, 30, 25, 12, 10]);
    for f in &top {
        assert!(
            close(f.self_fraction, f.self_samples as f64 / total as f64),
            "{f:?}"
        );
    }
    // Frames that are never a leaf have no self time and are not listed.
    let all = top_self_frames(PROFILE, 100).expect("all");
    assert!(all.iter().all(|f| f.self_samples > 0), "{all:?}");
    assert!(
        !all.iter()
            .any(|f| f.frame == "main" || f.frame == "Db::get")
    );
    assert_eq!(all.len(), 7);
    assert!(top_self_frames(PROFILE, 0).expect("n = 0").is_empty());
    assert!(top_self_frames("", 5).expect("empty").is_empty());
}

#[test]
fn profile_top_frames_break_ties_by_name() {
    let text = "r;zeta 5\nr;alpha 5\nr;mid 5\nr;alpha 0\nr;big 9\n";
    let top = top_self_frames(text, 4).expect("top");
    let names: Vec<&str> = top.iter().map(|f| f.frame.as_str()).collect();
    assert_eq!(names, vec!["big", "alpha", "mid", "zeta"]);
}

#[test]
fn profile_lock_wait_classifies_by_the_frame_nearest_the_leaf() {
    // Mutex: the __psynch_mutexwait stack (30), and the stack whose
    // nearest marked frame is pthread_mutex_lock under an rwlock (8).
    // Rwlock: pthread_rwlock_rdlock (12).
    let lw = lock_wait(PROFILE, 1_000_000, 1000).expect("lock wait");
    assert_eq!(lw.total_samples, 150);
    assert_eq!(lw.mutex_samples, 38);
    assert_eq!(lw.rwlock_samples, 12);
    assert_eq!(lw.mutex_ns_per_op, 38_000.0);
    assert_eq!(lw.rwlock_ns_per_op, 12_000.0);

    let none = lock_wait("main;run;compute 100\n", 1_000_000, 10).expect("no waits");
    assert_eq!((none.mutex_samples, none.rwlock_samples), (0, 0));
    assert_eq!((none.mutex_ns_per_op, none.rwlock_ns_per_op), (0.0, 0.0));

    let zero_ops = lock_wait(PROFILE, 1_000_000, 0).expect("zero ops");
    assert_eq!(zero_ops.mutex_samples, 38);
    assert_eq!(
        (zero_ops.mutex_ns_per_op, zero_ops.rwlock_ns_per_op),
        (0.0, 0.0)
    );

    // Large values do not overflow: 2^40 samples of 2^30 ns over 1 op.
    let big = lock_wait(
        &format!("a;pthread_mutex_lock {}\n", 1u64 << 40),
        1 << 30,
        1,
    )
    .expect("big");
    assert_eq!(big.mutex_ns_per_op, (1u128 << 70) as f64);
}

#[test]
fn profile_markers_cover_the_spec_names() {
    // Requirement 5 names pthread_mutex_lock, psynch_mutexwait and rwlock
    // waits.
    for m in ["pthread_mutex_lock", "psynch_mutexwait"] {
        assert!(MUTEX_WAIT.contains(&m), "{m}");
    }
    assert!(!RWLOCK_WAIT.is_empty());
    for m in RWLOCK_WAIT {
        let lw = lock_wait(&format!("x;{m} 1\n"), 1, 1).expect("parse");
        assert_eq!((lw.mutex_samples, lw.rwlock_samples), (0, 1), "{m}");
    }
    for m in MUTEX_WAIT {
        let lw = lock_wait(&format!("x;__{m} 1\n"), 1, 1).expect("parse");
        assert_eq!(
            (lw.mutex_samples, lw.rwlock_samples),
            (1, 0),
            "{m} as a substring"
        );
    }
}

#[test]
fn profile_corrupt_input_is_an_error_never_a_panic() {
    let base = PROFILE.as_bytes();
    for seed in seeds(8) {
        let mut rng = SimRng::new(seed);
        for trial in 0..200 {
            let mut bytes = base.to_vec();
            match rng.below(3) {
                0 => bytes.truncate(rng.below(bytes.len() as u64 + 1) as usize),
                1 => {
                    let i = rng.below(bytes.len() as u64) as usize;
                    bytes[i] ^= 1 << rng.below(8);
                }
                _ => {
                    for _ in 0..1 + rng.below(8) {
                        let i = rng.below(bytes.len() as u64) as usize;
                        bytes[i] = rng.next_u64() as u8;
                    }
                }
            }
            let text = String::from_utf8_lossy(&bytes);
            let ctx = format!("seed {seed} trial {trial}");
            // Ok or Err are both fine; a panic fails the test with `ctx`
            // printed by the hook below.
            let r = std::panic::catch_unwind(|| {
                let _ = parse_folded(&text);
                let _ = top_self_frames(&text, 5);
                let _ = lock_wait(&text, 1_000_000, 7);
            });
            assert!(r.is_ok(), "{ctx}: panicked on {text:?}");
        }
    }
}
