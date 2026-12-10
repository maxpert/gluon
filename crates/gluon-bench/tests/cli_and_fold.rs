//! Slice 007, added by the implementer: the `sample` converter behind
//! `scripts/profile`, and the command line end to end at a tiny size.
//! (The red tests in `harness.rs` and `threaded.rs` are untouched.)

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gluon_bench::profile::{
    demangle, fold_sample_output, lock_wait, parse_folded, top_self_frames,
};
use gluon_bench::record::RunRecord;

const SAMPLE: &str = "\
Analysis of sampling gluon-bench (pid 1) every 1 millisecond
----

Call graph:
    10 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)
    + 10 start  (in dyld) + 6652  [0x1]
    +   10 _pthread_join  (in libsystem_pthread.dylib) + 620  [0x2]
    +     10 __ulock_wait  (in libsystem_kernel.dylib) + 8  [0x3]
    8 Thread_2
    + 8 thread_start  (in libsystem_pthread.dylib) + 8  [0x4]
    +   8 _RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3get  (in gluon-bench) + 52  [0x5]  db.rs:1077
    +     5 _RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3pin  (in gluon-bench) + 40  [0x6]  db.rs:744
    +     ! 5 __psynch_mutexwait  (in libsystem_kernel.dylib) + 8  [0x7]
    +     1 pread  (in libsystem_kernel.dylib) + 8,4  [0x8]

Total number in stack (recursive counted multiple, when >=5):
        10 start
";

#[test]
fn demangles_v0_paths() {
    assert_eq!(
        demangle("_RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3get"),
        "gluon_storage::db::Db::get"
    );
    assert_eq!(demangle("pread"), "pread");
    assert_eq!(demangle("_R"), "_R");
    // Truncated and garbage input never panics.
    for bad in ["_R99999999999999999999x", "_RNv5ab", "_R7", "_Rs", "_R0_"] {
        let _ = demangle(bad);
    }
}

#[test]
fn folds_the_sample_call_graph() {
    let folded = fold_sample_output(SAMPLE).expect("fold");
    // The thread parked in pthread_join is dropped; self time is count
    // minus children.
    assert_eq!(
        folded,
        "Thread;thread_start;gluon_storage::db::Db::get 2\n\
         Thread;thread_start;gluon_storage::db::Db::get;gluon_storage::db::Db::pin;__psynch_mutexwait 5\n\
         Thread;thread_start;gluon_storage::db::Db::get;pread 1\n"
    );
    let stacks = parse_folded(&folded).expect("parse back");
    assert_eq!(stacks.len(), 3);
    let top = top_self_frames(&folded, 1).expect("top");
    assert_eq!(top[0].frame, "__psynch_mutexwait");
    let lw = lock_wait(&folded, 1_000_000, 4).expect("lock wait");
    assert_eq!(lw.mutex_samples, 5);
    assert_eq!(lw.mutex_ns_per_op, 1_250_000.0);
}

#[test]
fn fold_rejects_text_without_a_call_graph() {
    assert!(fold_sample_output("").is_err());
    assert!(fold_sample_output("no graph here\n").is_err());
    // A child that outweighs its parent is an error, not a panic.
    let bad = "Call graph:\n    1 Thread_1\n    + 5 child  (in x) + 1  [0x1]\n";
    assert!(fold_sample_output(bad).is_err());
}

fn bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench")
}

#[test]
fn cli_load_run_report_end_to_end() {
    let dir: PathBuf = env::temp_dir().join(format!("gluon-bench-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let d = dir.to_str().unwrap();
    let out = dir.join("out.jsonl");
    let o = out.to_str().unwrap();
    fs::create_dir_all(&dir).unwrap();

    let common = [
        "--dir",
        d,
        "--keys",
        "500",
        "--value-size",
        "50",
        "--out",
        o,
    ];
    let r = bin(&[&["load"][..], &common[..]].concat());
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    // A second load into the same directory is refused.
    assert!(!bin(&[&["load"][..], &common[..]].concat()).status.success());

    for w in ["ycsb-a", "ycsb-e", "scanall", "readmissing"] {
        let r = bin(&["run", w, "--dir", d, "--ops", "300", "--out", o]);
        assert!(
            r.status.success(),
            "{w}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    for readers in ["1", "2"] {
        let r = bin(&[
            "run",
            "ycsb-c",
            "--dir",
            d,
            "--ops",
            "300",
            "--readers",
            readers,
            "--writers",
            "1",
            "--out",
            o,
        ]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    }

    let text = fs::read_to_string(&out).unwrap();
    let records: Vec<RunRecord> = text
        .lines()
        .filter_map(|l| RunRecord::from_json_line(l).ok())
        .collect();
    assert_eq!(records.len(), 7, "{text}");
    assert_eq!(records[0].workload, "load-sequential");
    assert_eq!(records[0].key_count, 500);
    assert_eq!(records[1].workload, "ycsb-a");
    assert_eq!(records[1].key_count, 500, "run reads the dataset meta");
    assert_eq!(records[1].ops, 300);

    let rep = bin(&["report", o]);
    let rep = String::from_utf8_lossy(&rep.stdout).to_string();
    assert!(
        rep.contains("ycsb-a") && rep.contains("reader scaling: ycsb-c"),
        "{rep}"
    );
    assert!(rep.contains("100.0%"), "one reader is 100%: {rep}");

    let bad = bin(&["run", "ycsb-a", "--dir", d, "--bogus", "1"]);
    assert!(!bad.status.success());
    assert_ne!(bad.status.code(), Some(101));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fold_drops_the_paced_writers_sleep() {
    let text = "Call graph:\n    10 Thread_1\n    + 10 work  (in x) + 1  [0x1]\n    +   6 nanosleep  (in libsystem_c.dylib) + 1  [0x2]\n    +     6 __semwait_signal  (in libsystem_kernel.dylib) + 8  [0x3]\n    +   4 pread  (in libsystem_kernel.dylib) + 8  [0x4]\n";
    let folded = fold_sample_output(text).expect("fold");
    assert_eq!(folded, "Thread;work;pread 4\n");
}
