//! Slice 023, acceptance 5: `--settle compact` runs Gluon's full
//! compaction (`Db::compact_all`) and leaves one level; `--settle levels`
//! keeps the trigger-only settle (`flush` then `compact`). The meta line
//! records which one ran.
//!
//! The store is 20k keys with small tables and level targets, so the
//! trigger-only shape spans several levels (L1 256 KiB, multiplier 4; it
//! ends near `[0, 5, 18, 22]`), and with `--gluon-background inline` so the
//! shape is deterministic: in `threads` a worker compacting during the
//! settle could leave the full compaction's level over its target, and
//! move it on before the meta line is written.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("gluon-023-{}-{tag}-{n}", std::process::id()));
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

/// The engine options of every command here.
const OPTS: &[&str] = &[
    "--memtable-bytes",
    "64K",
    "--table-bytes",
    "64K",
    "--l0-trigger",
    "4",
    "--level-base-bytes",
    "256K",
    "--level-multiplier",
    "4",
    "--gluon-background",
    "inline",
];

fn metas(path: &Path) -> Vec<Value> {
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

/// The meta line's shape: files and entries per level, checked for
/// consistency with `l0_files` and `l0_entries`.
fn shape(meta: &Value) -> (Vec<u64>, Vec<u64>) {
    let files = u64s(&meta["files_per_level"]);
    let entries = u64s(&meta["entries_per_level"]);
    assert_eq!(files.len(), entries.len(), "{meta}");
    assert_eq!(
        meta["l0_files"].as_u64(),
        Some(files.first().copied().unwrap_or(0)),
        "{meta}"
    );
    assert_eq!(
        meta["l0_entries"].as_u64(),
        Some(entries.first().copied().unwrap_or(0)),
        "{meta}"
    );
    (files, entries)
}

fn non_empty(files: &[u64]) -> Vec<usize> {
    files
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, _)| i)
        .collect()
}

/// Loads 20k keys with `--settle settle`; returns the dir and meta line.
fn load(tag: &str, settle: &str) -> (TempDir, Value) {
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
            "--keys",
            "20000",
            "--value-size",
            "100",
            "--settle",
            settle,
        ][..],
        OPTS,
    ]
    .concat());
    let m = metas(&out);
    assert_eq!(m.len(), 1, "one meta line");
    (t, m.into_iter().next().unwrap())
}

/// Checks a `--settle levels` meta line: the trigger-only shape, over
/// several levels. Returns its deepest level.
fn check_levels(meta: &Value) -> usize {
    assert_eq!(meta["settle"], "levels", "{meta}");
    let (files, entries) = shape(meta);
    assert_eq!(
        files.first().copied().unwrap_or(0),
        0,
        "flush then compact empties L0: {meta}"
    );
    let levels = non_empty(&files);
    assert!(
        levels.len() >= 2,
        "the trigger-only settle of 20k keys spans several levels here: {meta}"
    );
    assert_eq!(entries.iter().sum::<u64>(), KEYS, "{meta}");
    *levels.last().unwrap()
}

/// Checks a `--settle compact` meta line: one level, below L1, holding
/// every key. Returns the level.
fn check_compact(meta: &Value) -> usize {
    assert_eq!(meta["settle"], "compact", "{meta}");
    let (files, entries) = shape(meta);
    let levels = non_empty(&files);
    assert_eq!(
        levels.len(),
        1,
        "--settle compact must leave every table in one level: {meta}"
    );
    let d = levels[0];
    assert!(
        d >= 2,
        "the data spans L1 and deeper before the settle: {meta}"
    );
    assert_eq!(entries[d], KEYS, "one version per key, all in L{d}: {meta}");
    assert_eq!(entries.iter().sum::<u64>(), KEYS, "{meta}");
    d
}

#[test]
fn settle_compact_gives_one_level_and_levels_the_trigger_only_shape() {
    let (_tl, levels) = load("levels", "levels");
    let deepest = check_levels(&levels);
    let (_tc, compact) = load("compact", "compact");
    let d = check_compact(&compact);
    // `compact_all` compacts into the deepest level after its flush; the
    // trigger-only settle can only have pushed data further down.
    assert!(
        d <= deepest,
        "--settle compact ended in L{d}, below the trigger-only shape's deepest L{deepest}"
    );
}

#[test]
fn run_records_the_settle_mode_it_ran() {
    let (t, meta) = load("run", "none");
    assert_eq!(meta["settle"], "none", "{meta}");
    let dir = t.0.join("data");
    let run = |settle: &str, out: &str| -> Value {
        let out = t.0.join(out);
        ok(&[
            &[
                "run",
                "readrandom",
                "--dir",
                dir.to_str().unwrap(),
                "--ops",
                "1000",
                "--settle",
                settle,
                "--out",
                out.to_str().unwrap(),
            ][..],
            OPTS,
        ]
        .concat());
        let m = metas(&out);
        assert_eq!(m.len(), 1, "one meta line");
        m.into_iter().next().unwrap()
    };
    let levels = run("levels", "levels.jsonl");
    check_levels(&levels);
    let compact = run("compact", "compact.jsonl");
    check_compact(&compact);
}
