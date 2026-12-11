//! RocksDB's `cache.data_block_entries` meta field is live: after a small
//! load and a `readrandom` at 1 MiB it is `Some(n)` with `n > 0`, and the
//! usage is within the capacity (the 2026-12-11b head-to-head had it null).

#![cfg(feature = "rocksdb")]

use std::env;
use std::fs;
use std::process::Command;

use serde_json::Value;

fn ok(args: &[&str]) {
    let r = Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench");
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn rocksdb_entry_count_is_live() {
    let root = env::temp_dir().join(format!("gluon-rocks-cache-meta-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp dir");
    let db = root.join("data");
    let load = root.join("load.jsonl");
    let out = root.join("run.jsonl");
    let (db, load, out) = (
        db.to_str().unwrap(),
        load.to_str().unwrap(),
        out.to_str().unwrap(),
    );
    ok(&[
        "load",
        "--engine",
        "rocksdb",
        "--dir",
        db,
        "--keys",
        "20000",
        "--value-size",
        "100",
        "--out",
        load,
    ]);
    ok(&[
        "run",
        "readrandom",
        "--engine",
        "rocksdb",
        "--dir",
        db,
        "--ops",
        "4000",
        "--dist",
        "uniform",
        "--block-cache",
        "1M",
        "--out",
        out,
    ]);
    let meta = fs::read_to_string(out)
        .expect("read out")
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|v| v["kind"] == "meta")
        .expect("a meta line");
    let cache = &meta["cache"];
    let n = cache["data_block_entries"]
        .as_u64()
        .unwrap_or_else(|| panic!("entry count null: {meta}"));
    assert!(n > 0, "{meta}");
    let usage = cache["usage_bytes"].as_u64().unwrap();
    assert!(usage <= 1 << 20, "usage above capacity: {meta}");
    let _ = fs::remove_dir_all(&root);
}
