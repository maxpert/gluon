//! Slice 008 (RocksDB half), red tests: the `Engine` abstraction. M0's
//! `Db` implements it, and `run_engine` / `run_threaded_engine` give what
//! `run` / `run_threaded` give. (Default features: no RocksDB.)

use std::sync::Arc;

use gluon_bench::counting_fs::CountingFs;
use gluon_bench::engine::Engine;
use gluon_bench::runner::{run, run_engine};
use gluon_bench::threaded::{Threads, run_threaded, run_threaded_engine, split_ops};
use gluon_bench::workload::{
    Distribution, LoadOrder, Op, Workload, WorkloadSpec, generate, load_ops,
};
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

fn spec() -> WorkloadSpec {
    WorkloadSpec {
        key_count: 100,
        key_size: 16,
        value_size: 32,
        op_count: 200,
        distribution: Distribution::Uniform,
        scan_len: 10,
        seed: 7,
    }
}

fn store() -> (Db, CountingFs) {
    let io = CountingFs::new(Arc::new(SimFs::new()));
    let db = Db::open(
        Arc::new(io.clone()),
        std::path::Path::new("/e"),
        Options {
            memtable_bytes: 2048,
            ..Options::default()
        },
    )
    .expect("open");
    let load: Vec<Op> = load_ops(&spec(), LoadOrder::Sequential).collect();
    run(&db, load, &io).expect("load");
    db.flush().expect("flush");
    (db, io)
}

#[test]
fn db_is_an_engine_by_hand() {
    let (db, _) = store();
    let e: &dyn Engine = &db;
    assert_eq!(e.get(b"nope").expect("get"), None);
    e.write_batch(&[
        (b"zz1".as_slice(), b"1".as_slice()),
        (b"zz2".as_slice(), b"2".as_slice()),
    ])
    .expect("write");
    assert_eq!(e.get(b"zz2").expect("get"), Some(b"2".to_vec()));
    let got = e.scan(b"zz", 5).expect("scan");
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].0, b"zz1".to_vec());
}

#[test]
fn run_engine_equals_run() {
    for w in [
        Workload::YcsbA,
        Workload::YcsbE,
        Workload::ReadRandom,
        Workload::ScanAll,
    ] {
        let (a, ia) = store();
        let (b, ib) = store();
        let ra = run(&a, generate(w, &spec()), &ia).expect("run");
        let rb = run_engine(&b, generate(w, &spec()), &ib).expect("run_engine");
        assert_eq!(ra.counts, rb.counts, "{w}");
        assert_eq!(ra.io, rb.io, "{w}");
        assert_eq!(ra.reads_per_query, rb.reads_per_query, "{w}");
    }
}

#[test]
fn run_threaded_engine_equals_run_threaded() {
    let (reads, writes) = split_ops(generate(Workload::YcsbB, &spec()));
    let t = Threads {
        readers: 2,
        writers: 1,
    };
    let (a, ia) = store();
    let (b, ib) = store();
    let ra = run_threaded(&a, reads.clone(), writes.clone(), t, &ia).expect("run");
    let rb = run_threaded_engine(&b, reads, writes, t, &ib).expect("run_engine");
    assert_eq!(ra.read_counts, rb.read_counts);
    assert_eq!(ra.write_counts, rb.write_counts);
    assert_eq!(
        a.scan(&[], None, usize::MAX).expect("a"),
        b.scan(&[], None, usize::MAX).expect("b")
    );
}
