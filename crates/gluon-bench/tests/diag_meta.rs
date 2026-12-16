//! Diagnosis fields of a threaded run's meta line: `reader_spans_ns`,
//! `reader_ops_each`, `frame_stats` and `helper`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) {
    let o = Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn threaded_meta_carries_diagnosis_fields() {
    let t = Dir(env::temp_dir().join(format!("gluon-diag-{}", std::process::id())));
    let _ = fs::remove_dir_all(&t.0);
    fs::create_dir_all(&t.0).unwrap();
    let data = t.0.join("data");
    let data = data.to_str().unwrap();
    let small = [
        "--keys",
        "20000",
        "--value-size",
        "100",
        "--memtable-bytes",
        "64K",
        "--table-bytes",
        "64K",
    ];
    run(&[&["load", "--dir", data][..], &small].concat());
    let out = t.0.join("run.jsonl");
    let out = out.to_str().unwrap();
    run(&[
        &[
            "run",
            "readrandom",
            "--dir",
            data,
            "--ops",
            "2000",
            "--readers",
            "3",
            "--out",
            out,
        ][..],
        &small,
    ]
    .concat());
    let text = fs::read_to_string(out).unwrap();
    let m: Value = text
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|v| v["kind"] == "meta")
        .expect("meta");
    println!("{m}");
    let spans = m["reader_spans_ns"].as_array().expect("reader_spans_ns");
    assert_eq!(spans.len(), 3, "{m}");
    for s in spans {
        let s = s.as_array().unwrap();
        assert_eq!(s.len(), 2);
        assert!(s[1].as_u64().unwrap() >= s[0].as_u64().unwrap());
    }
    let ops = m["reader_ops_each"].as_array().expect("reader_ops_each");
    assert_eq!(ops.len(), 3);
    assert_eq!(ops.iter().map(|o| o.as_u64().unwrap()).sum::<u64>(), 2000);
    let f = &m["frame_stats"];
    assert!(f.is_object(), "{m}");
    for k in [
        "wired",
        "arena_frames",
        "wired_bytes",
        "fallbacks",
        "slabs",
        "frames_out",
        // Slice 058 (§2.3): the staging counters.
        "staged",
        "staging_full",
    ] {
        assert!(f.get(k).is_some(), "frame_stats.{k}: {m}");
    }
    let h = m.get("helper").expect("helper key");
    assert!(h.is_null() || h["helper_cores"].is_number(), "{m}");
}
