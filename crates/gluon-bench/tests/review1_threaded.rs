//! Review 1 regression tests: H1 (paced writer, thread spans), H3 (writer
//! seed), M1 (reads per query exclude compaction), M6 (semaphore waits), L4
//! (key size), L5 (load average).

use std::env;
use std::fs as stdfs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use gluon_bench::counting_fs::CountingFs;
use gluon_bench::process;
use gluon_bench::profile::lock_wait;
use gluon_bench::runner::run;
use gluon_bench::threaded::{Threads, run_threaded_detailed, split_ops, writer_stream};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, load_ops,
};
use gluon_storage::fs::{SimFs, StdFs};
use gluon_storage::{Db, Options};

fn spec(seed: u64) -> WorkloadSpec {
    WorkloadSpec {
        key_count: 2000,
        key_size: 16,
        value_size: 40,
        op_count: 20_000,
        distribution: Distribution::Uniform,
        scan_len: 10,
        seed,
    }
}

fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 8 << 10;
        o.wal_segment_bytes = 64 << 10;
        o.block_bytes = 256;
        o.table_bytes = 16 << 10;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 32 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

#[derive(Debug)]
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = env::temp_dir().join(format!("gluon-bench-r1-{}-{tag}", std::process::id()));
        let _ = stdfs::remove_dir_all(&p);
        stdfs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = stdfs::remove_dir_all(&self.0);
    }
}

fn loaded_std(dir: &std::path::Path, s: &WorkloadSpec) -> (Db, CountingFs) {
    let io = CountingFs::new(Arc::new(StdFs));
    let db = Db::open(Arc::new(io.clone()), &dir.join("db"), small()).unwrap();
    run(&db, load_ops(s, LoadOrder::Sequential), &io).unwrap();
    db.flush().unwrap();
    (db, io)
}

// H1 ------------------------------------------------------------------

#[test]
fn the_writer_is_active_across_the_readers_window() {
    for readers in [1usize, 2, 4] {
        // Few writes against many reads: an unpaced writer is a burst.
        let s = WorkloadSpec {
            op_count: 40_000,
            ..spec(11)
        };
        let tmp = TempDir::new(&format!("pace{readers}"));
        let (db, io) = loaded_std(&tmp.0, &s);
        let reads: Vec<Op> = generate(Workload::ReadRandom, &s).collect();
        let writes = writer_stream(&s, 300);
        let (r, d) = run_threaded_detailed(
            &db,
            reads,
            writes,
            Threads {
                readers,
                writers: 1,
            },
            &io,
        )
        .unwrap();
        assert_eq!(r.writer_ops, vec![300]);
        assert_eq!(d.reader_spans.len(), readers);
        assert_eq!(d.writer_spans.len(), 1);
        let cov = d.writer_coverage().expect("coverage");
        assert!(
            cov >= 0.9,
            "{readers} readers: the writer covers only {cov:.2} of the readers' span: {d:?}"
        );
    }
}

// H3 ------------------------------------------------------------------

fn keys(ops: &[Op]) -> Vec<Vec<u8>> {
    ops.iter()
        .map(|op| match op {
            Op::Read { key } | Op::Insert { key, .. } => key.clone(),
            other => panic!("unexpected {other:?}"),
        })
        .collect()
}

fn is_subsequence(needle: &[Vec<u8>], hay: &[Vec<u8>]) -> bool {
    let mut it = hay.iter();
    needle.iter().all(|n| it.any(|h| h == n))
}

#[test]
fn the_writers_keys_are_not_a_copy_of_the_readers() {
    let s = WorkloadSpec {
        key_count: 100_000,
        op_count: 6000,
        ..spec(5)
    };
    let reads: Vec<Op> = generate(Workload::ReadRandom, &s).collect();
    // The bug: the same seed made the writes a subsequence of the reads.
    let same_seed: Vec<Op> = generate(Workload::FillRandom, &s).take(300).collect();
    assert!(
        is_subsequence(&keys(&same_seed), &keys(&reads)),
        "the premise of the review no longer holds"
    );
    let writes = writer_stream(&s, 300);
    assert_eq!(writes.len(), 300);
    assert!(
        !is_subsequence(&keys(&writes), &keys(&reads)),
        "the writer replays the readers' keys"
    );
}

// M1 ------------------------------------------------------------------

#[test]
fn reads_per_query_exclude_compaction_reads() {
    let s = spec(3);
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let db = Db::open(Arc::new(io.clone()), std::path::Path::new("/b"), small()).unwrap();
    run(&db, load_ops(&s, LoadOrder::Sequential), &io).unwrap();
    db.flush().unwrap();

    // fillrandom does no query, but its flushes and compactions read.
    let r = run(&db, generate(Workload::FillRandom, &s), &io).unwrap();
    assert!(r.io.read_ops > 0, "precondition: compaction read something");
    assert_eq!(
        r.query_read_ops, 0,
        "compaction reads counted as query reads"
    );
    assert_eq!(r.query_read_bytes, 0);
    assert_eq!(r.background_read_ops(), r.io.read_ops);
    assert_eq!(r.query_reads_per_query(), 0.0);

    // A read-only run's reads are all query reads.
    let r = run(&db, generate(Workload::ReadRandom, &s), &io).unwrap();
    assert_eq!(r.query_read_ops, r.io.read_ops);
    assert_eq!(r.query_read_bytes, r.io.read_bytes);
    assert_eq!(r.background_read_ops(), 0);
    assert_eq!(r.query_reads_per_query(), r.reads_per_query);

    // A mixed run splits them: queries plus background is the total.
    let r = run(&db, generate(Workload::YcsbA, &s), &io).unwrap();
    assert!(r.query_read_ops > 0 && r.query_read_ops <= r.io.read_ops);
    assert_eq!(r.query_read_ops + r.background_read_ops(), r.io.read_ops);
}

#[test]
fn threaded_query_reads_exclude_the_writers_compaction() {
    let s = spec(4);
    let tmp = TempDir::new("m1");
    let (db, io) = loaded_std(&tmp.0, &s);
    let (reads, _) = split_ops(generate(Workload::ReadRandom, &s));
    let writes = writer_stream(&s, 3000);
    let before = io.counts();
    let (r, d) = run_threaded_detailed(
        &db,
        reads,
        writes,
        Threads {
            readers: 2,
            writers: 1,
        },
        &io,
    )
    .unwrap();
    assert!(r.io.read_ops >= d.query_read_ops);
    assert!(d.query_read_ops > 0);
    assert!(
        r.io.read_ops > d.query_read_ops,
        "the writer's flushes and compactions must read, and not count as queries"
    );
    let _ = before;
}

// M6 ------------------------------------------------------------------

#[test]
fn a_semaphore_wait_is_a_rwlock_wait_only_under_an_rwlock_context() {
    let n = |text: &str| lock_wait(text, 1, 1).unwrap().rwlock_samples;
    // A parked background thread (channel, scope, park).
    assert_eq!(
        n("Thread;std::thread::park;_dispatch_semaphore_wait_slow 9\n"),
        0
    );
    assert_eq!(
        n(
            "Thread;bg::flush_loop;std::sync::mpsc::recv;_dispatch_semaphore_wait_slow;semaphore_wait_trap 9\n"
        ),
        0
    );
    // Under an RwLock frame, or the engine's memtable (the lock's slow
    // path is inlined there).
    assert_eq!(
        n(
            "Thread;std::sys::sync::rwlock::queue::RwLock::read_contended;_dispatch_semaphore_wait_slow 4\n"
        ),
        4
    );
    assert_eq!(
        n(
            "Thread;exec_op;gluon_storage::memtable::Memtable::insert;_dispatch_semaphore_wait_slow 3\n"
        ),
        3
    );
}

// L4, L5 ----------------------------------------------------------------

fn bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn key_sizes_below_eight_are_rejected() {
    let tmp = TempDir::new("l4");
    let d = tmp.0.to_str().unwrap();
    let out = bin(&["load", "--dir", d, "--keys", "10", "--key-size", "4"]);
    assert!(!out.status.success());
    assert_ne!(out.status.code(), Some(101));
    assert!(String::from_utf8_lossy(&out.stderr).contains("key-size"));
}

#[test]
fn load_average_is_read_and_recorded() {
    let la = process::load_average().expect("load average");
    assert!(la.iter().all(|x| x.is_finite() && *x >= 0.0), "{la:?}");

    let tmp = TempDir::new("l5");
    let d = tmp.0.to_str().unwrap();
    let out = tmp.0.join("o.jsonl");
    let o = out.to_str().unwrap();
    assert!(
        bin(&["load", "--dir", d, "--keys", "300", "--out", o])
            .status
            .success()
    );
    assert!(
        bin(&["run", "ycsb-c", "--dir", d, "--ops", "200", "--out", o])
            .status
            .success()
    );
    assert!(
        bin(&[
            "run",
            "ycsb-b",
            "--dir",
            d,
            "--ops",
            "400",
            "--readers",
            "2",
            "--writers",
            "1",
            "--out",
            o
        ])
        .status
        .success()
    );
    let text = stdfs::read_to_string(&out).unwrap();
    let metas: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["kind"] == "meta")
        .collect();
    assert_eq!(metas.len(), 3, "one meta line per run: {text}");
    for m in &metas {
        assert_eq!(m["loadavg"].as_array().map(|a| a.len()), Some(3), "{m}");
        assert_eq!(m["timing"], "wall", "{m}");
    }
    assert_eq!(metas[2]["readers"], 2);
    assert_eq!(metas[2]["writers"], 1);
    assert!(
        metas[2]["writer_coverage"].as_f64().is_some(),
        "{}",
        metas[2]
    );
    assert!(metas[2]["query_reads_per_query"].as_f64().is_some());
}
