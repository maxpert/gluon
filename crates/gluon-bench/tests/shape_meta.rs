//! The meta line records the LSM shape (`l0_files`, `l0_entries`,
//! `files_per_level`, `entries_per_level`), and `--settle compact` leaves
//! no L0 table at the end of a load: for Gluon always, and for RocksDB
//! under `--features rocksdb`.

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
        let p = env::temp_dir().join(format!("gluon-shape-{}-{tag}-{n}", std::process::id()));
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

fn ok(args: &[&str]) {
    let r = bin(args);
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

const KEYS: u64 = 20_000;

/// Several 64 KiB memtables, and an L0 trigger that keeps the load from
/// compacting by itself.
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

/// The meta lines of an output file.
fn metas(path: &PathBuf) -> Vec<Value> {
    fs::read_to_string(path)
        .expect("read out")
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["kind"] == "meta")
        .collect()
}

fn u64s(v: &Value) -> Vec<u64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(|x| x.as_u64().expect("u64"))
        .collect()
}

/// Loads with `extra` options, returns the load's meta line.
fn load(tag: &str, extra: &[&str]) -> (TempDir, Value) {
    let t = TempDir::new(tag);
    let out = t.0.join("out.jsonl");
    let dir = t.0.join("data");
    ok(&[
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
    let m = metas(&out);
    assert_eq!(m.len(), 1, "one meta line");
    let meta = m.into_iter().next().unwrap();
    (t, meta)
}

fn check_fields(meta: &Value) -> (Vec<u64>, Vec<u64>) {
    let files = u64s(&meta["files_per_level"]);
    let entries = u64s(&meta["entries_per_level"]);
    assert!(!files.is_empty(), "{meta}");
    assert_eq!(files.len(), entries.len(), "{meta}");
    assert_eq!(meta["l0_files"].as_u64(), Some(files[0]), "{meta}");
    assert_eq!(meta["l0_entries"].as_u64(), Some(entries[0]), "{meta}");
    (files, entries)
}

#[test]
fn gluon_meta_line_carries_the_shape() {
    let (_t, meta) = load("g-shape", &[]);
    let (files, entries) = check_fields(&meta);
    assert_eq!(meta["settle"], "none");
    assert!(files[0] > 1, "the unsettled load leaves L0 tables: {meta}");
    assert_eq!(entries.iter().sum::<u64>(), KEYS, "{meta}");
}

#[test]
fn gluon_settle_compact_leaves_no_l0() {
    let (t, meta) = load("g-settle", &["--settle", "compact"]);
    let (files, entries) = check_fields(&meta);
    assert_eq!(meta["settle"], "compact");
    assert_eq!(meta["l0_files"], 0, "{meta}");
    assert_eq!(meta["l0_entries"], 0, "{meta}");
    assert!(files.iter().sum::<u64>() > 0, "{meta}");
    assert_eq!(entries.iter().sum::<u64>(), KEYS, "{meta}");

    // A run's meta line carries the shape too.
    let out = t.0.join("run.jsonl");
    ok(&[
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
        "--settle",
        "compact",
        "--out",
        out.to_str().unwrap(),
    ]);
    let m = metas(&out);
    assert_eq!(m.len(), 1);
    check_fields(&m[0]);
    assert_eq!(m[0]["l0_files"], 0, "{}", m[0]);
}

#[test]
fn settle_rejects_unknown_modes() {
    let t = TempDir::new("bad");
    let r = bin(&[
        "load",
        "--dir",
        t.0.join("d").to_str().unwrap(),
        "--keys",
        "10",
        "--settle",
        "full",
    ]);
    assert!(!r.status.success());
}

#[cfg(feature = "rocksdb")]
mod rocks {
    use super::*;

    const ROCKS: &[&str] = &["--engine", "rocksdb"];

    #[test]
    fn rocksdb_meta_line_carries_the_shape() {
        let (_t, meta) = load("r-shape", ROCKS);
        let (files, _entries) = check_fields(&meta);
        assert_eq!(meta["settle"], "none");
        assert!(files.iter().sum::<u64>() > 0, "{meta}");
    }

    #[test]
    fn rocksdb_settle_compact_leaves_no_l0() {
        let (_t, meta) = load("r-settle", &[ROCKS, &["--settle", "compact"]].concat());
        let (files, entries) = check_fields(&meta);
        assert_eq!(meta["settle"], "compact");
        assert_eq!(meta["l0_files"], 0, "{meta}");
        assert!(files.iter().sum::<u64>() > 0, "{meta}");
        assert_eq!(entries.iter().sum::<u64>(), KEYS, "{meta}");
    }
}
