//! `--gluon-background`, `--max-imms` and `--l0-stop-trigger`: parsed,
//! recorded in the meta line, and `--settle compact` still ends a load with
//! no L0 table in `threads` mode.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("gluon-bg-{}-{tag}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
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

const SMALL: &[&str] = &[
    "--keys",
    "20000",
    "--value-size",
    "100",
    "--memtable-bytes",
    "64K",
    "--table-bytes",
    "64K",
    "--l0-trigger",
    "1000",
];

fn first_meta(path: &PathBuf) -> Option<Value> {
    fs::read_to_string(path).ok().and_then(|text| {
        text.lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v["kind"] == "meta")
    })
}

/// Loads with `extra`; returns the temp dir, the output, and the meta line
/// if there is one.
fn load(tag: &str, extra: &[&str]) -> (TempDir, Output, Option<Value>) {
    let t = TempDir::new(tag);
    let out = t.0.join("out.jsonl");
    let dir = t.0.join("data");
    let r = bin(&[
        &[
            "load",
            "--dir",
            dir.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ][..],
        SMALL,
        extra,
    ]
    .concat());
    let meta = first_meta(&out);
    (t, r, meta)
}

fn load_ok(tag: &str, extra: &[&str]) -> (TempDir, Value) {
    let (t, r, meta) = load(tag, extra);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    (t, meta.expect("meta line"))
}

#[test]
fn defaults_are_threads_2_12() {
    let (_t, meta) = load_ok("default", &[]);
    assert_eq!(meta["gluon_background"], "threads", "{meta}");
    assert_eq!(meta["max_imms"], 2, "{meta}");
    assert_eq!(meta["l0_stop_trigger"], 12, "{meta}");
}

#[test]
fn flags_are_recorded() {
    let (_t, meta) = load_ok(
        "flags",
        &[
            "--gluon-background",
            "inline",
            "--max-imms",
            "3",
            "--l0-stop-trigger",
            "2000",
        ],
    );
    assert_eq!(meta["gluon_background"], "inline", "{meta}");
    assert_eq!(meta["max_imms"], 3, "{meta}");
    assert_eq!(meta["l0_stop_trigger"], 2000, "{meta}");
}

#[test]
fn bad_background_value_is_rejected() {
    let (_t, r, meta) = load("bad", &["--gluon-background", "manual"]);
    assert!(!r.status.success());
    assert!(meta.is_none());
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("--gluon-background"), "{err}");
}

#[test]
fn bad_numbers_are_rejected() {
    let (_t, r, _) = load("bad-imms", &["--max-imms", "x"]);
    assert!(!r.status.success());
    let (_t, r, _) = load("bad-stop", &["--l0-stop-trigger", "-1"]);
    assert!(!r.status.success());
}

#[test]
fn threads_settle_compact_leaves_no_l0() {
    let (t, meta) = load_ok(
        "threads-settle",
        &["--gluon-background", "threads", "--settle", "compact"],
    );
    assert_eq!(meta["gluon_background"], "threads", "{meta}");
    assert_eq!(meta["settle"], "compact");
    assert_eq!(meta["l0_files"], 0, "{meta}");
    let files: u64 = meta["files_per_level"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .sum();
    assert!(files > 0, "{meta}");

    // A run in threads mode records the setting too, and closes cleanly.
    let out = t.0.join("run.jsonl");
    let r = bin(&[
        "run",
        "readrandom",
        "--dir",
        t.0.join("data").to_str().unwrap(),
        "--ops",
        "1000",
        "--memtable-bytes",
        "64K",
        "--table-bytes",
        "64K",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let m = first_meta(&out).expect("meta");
    assert_eq!(m["gluon_background"], "threads", "{m}");
}
