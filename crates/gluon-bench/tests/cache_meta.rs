//! The meta line records the detected I/O alignment (`io_align_offset`,
//! `io_align_memory`) and the Gluon cache's entry count
//! (`cache.data_block_entries`, from `Db::cache_entries`).
//!
//! An entry is a value block, unpacked, with the keys of its rows. It is charged
//! at least [`PAGE_CHARGE`] and, for the short keys and values here, at most two
//! pages, plus `ENTRY_OVERHEAD`, on the buffered `StdFs` and on the uncached one
//! alike: `usage / entries` checks that end to end.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::table_base::pages::PAGE_SIZE;

use serde_json::Value;

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("gluon-cache-meta-{}-{tag}-{n}", std::process::id()));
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

fn metas(path: &PathBuf) -> Vec<Value> {
    fs::read_to_string(path)
        .expect("read out")
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["kind"] == "meta")
        .collect()
}

fn check_alignment(meta: &Value) {
    for f in ["io_align_offset", "io_align_memory"] {
        let a = meta[f]
            .as_u64()
            .unwrap_or_else(|| panic!("{f} missing: {meta}"));
        assert!(
            a.is_power_of_two() && (512..=65536).contains(&a),
            "{f} = {a}: {meta}"
        );
    }
}

/// Loads 20,000 keys, then runs `readrandom` with a 1 MiB cache, with and
/// without `--uncached`, and checks both meta lines.
#[test]
fn meta_records_alignment_and_cache_entries() {
    let t = TempDir::new("g");
    let dir = t.0.join("data");
    let dir = dir.to_str().unwrap();
    let out = t.0.join("load.jsonl");
    ok(&[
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
        out.to_str().unwrap(),
    ]);
    check_alignment(&metas(&out)[0]);

    for uncached in [false, true] {
        let out = t.0.join(format!("run-{uncached}.jsonl"));
        let mut args = vec![
            "run",
            "readrandom",
            "--dir",
            dir,
            "--ops",
            "4000",
            "--dist",
            "uniform",
            "--block-cache",
            "1M",
            "--out",
            out.to_str().unwrap(),
        ];
        if uncached {
            args.push("--uncached");
        }
        ok(&args);
        let m = metas(&out);
        assert_eq!(m.len(), 1);
        let meta = &m[0];
        let ctx = format!("uncached {uncached}: {meta}");
        check_alignment(meta);
        let cache = &meta["cache"];
        let entries = cache["data_block_entries"]
            .as_u64()
            .unwrap_or_else(|| panic!("no entry count: {ctx}"));
        let usage = cache["usage_bytes"].as_u64().unwrap();
        assert!(entries > 0, "no cached block: {ctx}");
        assert!(usage <= 1 << 20, "usage above capacity: {ctx}");
        assert!(
            usage >= entries * (PAGE_CHARGE + ENTRY_OVERHEAD),
            "usage below the least charge of its entries: {ctx}"
        );
        assert!(
            usage <= entries * (2 * PAGE_SIZE as u64 + ENTRY_OVERHEAD),
            "{} B per entry is more than two pages plus ENTRY_OVERHEAD: {ctx}",
            usage / entries
        );
        assert!(
            cache["charge_policy"]
                .as_str()
                .is_some_and(|p| p.contains("unpacked value block")),
            "charge policy: {ctx}"
        );
    }
}
