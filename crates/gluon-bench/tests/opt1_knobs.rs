//! The lean-page knob and every compression knob is a `gluon-bench` flag, is applied to
//! the store, and is recorded in the meta line of every run record (`load` and
//! `run`).
//!
//! The flags and the `settings` entry of the meta line each one is recorded
//! under (the `Options` field's path):
//!
//! | Flag | Setting | Recorded value |
//! |---|---|---|
//! | `--lean-pages on\|off` | `lean_pages` | `true`, `false` |
//! | `--codec none\|simdlz` | `compression.codec` | `none`, `simdlz` |
//! | `--bottommost-codec none\|simdlz` | `compression.bottommost_codec` | `none`, `simdlz` |
//! | `--min-value-bytes N` | `compression.min_value_bytes` | `N` |
//! | `--compression-threads N` | `compression.threads` | `N` |
//!
//! Without a flag, each entry is present and records what the store ran
//! with (`Options::default()`'s value). `RunRecord` does not grow (its tests
//! pin its fields), so the knobs live in the meta line that follows each
//! record, as every other engine setting does.
//!
//! Left open: the spelling of `compression.bottommost_codec` when it is unset
//! (= the same as `codec`); the test checks only that the entry exists.
//!
//! Applied: the codec of a load is in its tables' footers. Refused: an
//! out-of-range or unknown knob value fails the command (exit status not 0),
//! naming the flag or the field; nothing is clamped or wrapped. No experiment
//! switch: no `PACK_MIN`, `GLUON_POC` or `poc_` in `crates/gluon-bench/src`.
//!
//! Run: `cargo test -p gluon-bench --release --test opt1_knobs`.

use std::env;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_bench::record::RunRecord;
use gluon_storage::Options;
use gluon_storage::compress::Codec;
use gluon_storage::table::parse_footer;
use gluon_storage::table_base::footer::Footer;
use gluon_storage::table_base::pages::{ObjectIdentity, PAGE_SIZE, PageBuf};
use serde_json::Value;

#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("gluon-opt1-knobs-{}-{tag}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> String {
        self.0
            .join(name)
            .to_str()
            .expect("utf-8 temp dir")
            .to_owned()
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
        "{args:?} failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

/// The meta lines of an output file, in order (each follows its record).
fn metas(path: &str) -> Vec<Value> {
    let text = fs::read_to_string(path).expect("read out");
    let mut recs = 0;
    let mut out = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        if RunRecord::from_json_line(l).is_ok() {
            recs += 1;
        } else {
            let v: Value = serde_json::from_str(l).expect("json");
            assert_eq!(v["kind"], "meta", "{l}");
            out.push(v);
        }
    }
    assert_eq!(recs, out.len(), "one meta line per run record");
    out
}

fn setting<'a>(meta: &'a Value, key: &str) -> Option<&'a str> {
    meta["settings"]
        .as_array()?
        .iter()
        .find(|p| p[0] == key)
        .and_then(|p| p[1].as_str())
}

/// Every knob's `settings` entry (module docs' table).
const KNOB_SETTINGS: &[&str] = &[
    "lean_pages",
    "compression.codec",
    "compression.bottommost_codec",
    "compression.min_value_bytes",
    "compression.threads",
];

/// A small data set: a few tables, values above every `min_value_bytes` used here.
const SMALL: &[&str] = &[
    "--keys",
    "2000",
    "--value-size",
    "1500",
    "--memtable-bytes",
    "256K",
    "--table-bytes",
    "256K",
];

/// Each meta line has every knob's entry, and `want`'s entries hold the
/// given values. Returns the failures.
fn check_meta(meta: &Value, want: &[(&str, String)], what: &str, fails: &mut Vec<String>) {
    for k in KNOB_SETTINGS {
        if setting(meta, k).is_none() {
            fails.push(format!(
                "{what}: no `{k}` entry in the meta line's settings"
            ));
        }
    }
    for (k, v) in want {
        match setting(meta, k) {
            Some(got) if got == v => {}
            got => fails.push(format!("{what}: `{k}` is {got:?}, want {v:?}")),
        }
    }
}

fn codec_name(c: Codec) -> &'static str {
    match c {
        Codec::None => "none",
        Codec::Simdlz => "simdlz",
    }
}

/// With no knob flag, every entry is present in the load's and the run's meta
/// lines and records `Options::default()`.
#[test]
fn every_knob_is_recorded_at_its_default() {
    let t = TempDir::new("defaults");
    let (out, d) = (t.path("out.jsonl"), t.path("data"));
    ok(&[&["load", "--dir", &d, "--out", &out][..], SMALL].concat());
    ok(&[
        "run",
        "readrandom",
        "--dir",
        &d,
        "--ops",
        "500",
        "--memtable-bytes",
        "256K",
        "--out",
        &out,
    ]);
    let o = Options::default();
    let want = vec![
        ("lean_pages", o.lean_pages.to_string()),
        (
            "compression.codec",
            codec_name(o.compression.codec).to_owned(),
        ),
        (
            "compression.min_value_bytes",
            o.compression.min_value_bytes.to_string(),
        ),
        ("compression.threads", o.compression.threads.to_string()),
    ];
    let ms = metas(&out);
    assert_eq!(ms.len(), 2, "a load and a run");
    let mut fails = Vec::new();
    for (i, m) in ms.iter().enumerate() {
        check_meta(m, &want, &format!("meta line {i} (defaults)"), &mut fails);
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A load and a run, each with every knob set away from its default (and to
/// different values), record each flag's value.
#[test]
fn every_knob_flag_is_recorded_in_every_run_record() {
    let t = TempDir::new("flags");
    let (out, d) = (t.path("out.jsonl"), t.path("data"));
    let load_knobs: &[&str] = &[
        "--lean-pages",
        "on",
        "--codec",
        "simdlz",
        "--bottommost-codec",
        "none",
        "--min-value-bytes",
        "256",
        "--compression-threads",
        "3",
    ];
    let run_knobs: &[&str] = &[
        "--lean-pages",
        "off",
        "--codec",
        "none",
        "--bottommost-codec",
        "simdlz",
        "--min-value-bytes",
        "65536",
        "--compression-threads",
        "16",
    ];
    ok(&[&["load", "--dir", &d, "--out", &out][..], SMALL, load_knobs].concat());
    ok(&[
        &[
            "run",
            "readrandom",
            "--dir",
            &d,
            "--ops",
            "500",
            "--memtable-bytes",
            "256K",
            "--out",
            &out,
        ][..],
        run_knobs,
    ]
    .concat());
    let s = |k: &'static str, v: &str| (k, v.to_owned());
    let want_load = [
        s("lean_pages", "true"),
        s("compression.codec", "simdlz"),
        s("compression.bottommost_codec", "none"),
        s("compression.min_value_bytes", "256"),
        s("compression.threads", "3"),
    ];
    let want_run = [
        s("lean_pages", "false"),
        s("compression.codec", "none"),
        s("compression.bottommost_codec", "simdlz"),
        s("compression.min_value_bytes", "65536"),
        s("compression.threads", "16"),
    ];
    let ms = metas(&out);
    assert_eq!(ms.len(), 2, "a load and a run");
    let mut fails = Vec::new();
    check_meta(&ms[0], &want_load, "load", &mut fails);
    check_meta(&ms[1], &want_run, "run", &mut fails);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The footers of every `*.gtb` table in `db_dir` (parsed under their own
/// identity, as `gluon_bench::engine::gluon_index_filter_bytes` does).
fn footers(db_dir: &Path) -> Vec<Footer> {
    let mut out = Vec::new();
    for entry in fs::read_dir(db_dir).expect("read db dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("gtb") {
            continue;
        }
        let mut f = fs::File::open(&path).expect("open table");
        let len = f.metadata().expect("metadata").len();
        let pages = u32::try_from(len / PAGE_SIZE as u64).expect("pages");
        f.seek(SeekFrom::Start(len - PAGE_SIZE as u64))
            .expect("seek");
        let mut page: PageBuf = [0u8; PAGE_SIZE];
        f.read_exact(&mut page).expect("read footer");
        let u64_at = |at: usize| u64::from_le_bytes(page[at..at + 8].try_into().unwrap());
        let mut store_uuid = [0u8; 16];
        store_uuid.copy_from_slice(&page[0x20..0x30]);
        let identity = ObjectIdentity {
            store_uuid,
            origin_shard: u32::from_le_bytes(page[0x30..0x34].try_into().unwrap()),
            object_id: u64_at(0x10),
            nonce: u64_at(0x18),
        };
        out.push(
            parse_footer(&page, pages, &identity)
                .unwrap_or_else(|e| panic!("{}: footer: {e}", path.display())),
        );
    }
    out
}

/// The flags are applied, not only recorded: a load with no knob flag packs the
/// keys of its small rows (the values are noise), and one with `--codec none` does not.
#[test]
fn the_codec_flag_is_applied_to_the_tables() {
    let small: Vec<&str> = SMALL
        .iter()
        .map(|a| if *a == "1500" { "100" } else { *a })
        .collect();
    for (flags, packed) in [(&[][..], true), (&["--codec", "none"][..], false)] {
        let t = TempDir::new("codec");
        let (out, d) = (t.path("out.jsonl"), t.path("data"));
        ok(&[&["load", "--dir", &d, "--out", &out][..], &small, flags].concat());
        let fs = footers(&Path::new(&d).join("db"));
        assert!(!fs.is_empty(), "{flags:?}: the load wrote no table");
        for f in &fs {
            assert_eq!(f.codec.codec_mask != 0, packed, "{flags:?}: codec_mask");
        }
    }
}

/// An out-of-range or unknown knob value fails the command, naming the
/// flag or the field: the bench neither clamps nor wraps a value into range. A
/// flag the bench does not know ("unknown option") is not a refusal of its
/// value.
#[test]
fn out_of_range_knob_flags_are_refused() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["--codec", "lz4"], &["--codec"]),
        (&["--bottommost-codec", "zstd"], &["--bottommost-codec"]),
        (
            &["--min-value-bytes", "63"],
            &["--min-value-bytes", "min_value_bytes"],
        ),
        (
            &["--min-value-bytes", "65537"],
            &["--min-value-bytes", "min_value_bytes"],
        ),
        (
            &["--compression-threads", "0"],
            &["--compression-threads", "compression.threads"],
        ),
        (
            &["--compression-threads", "17"],
            &["--compression-threads", "compression.threads"],
        ),
    ];
    let mut fails = Vec::new();
    for (i, (flags, names)) in cases.iter().enumerate() {
        let t = TempDir::new("bad");
        let (out, d) = (t.path("out.jsonl"), t.path("data"));
        let r = bin(&[&["load", "--dir", &d, "--out", &out][..], SMALL, flags].concat());
        let err = String::from_utf8_lossy(&r.stderr);
        if r.status.success() {
            fails.push(format!("case {i} {flags:?}: the load succeeded (clamped?)"));
        } else if err.contains("unknown option") {
            fails.push(format!("case {i} {flags:?}: the flag is not known: {err}"));
        } else if !names.iter().any(|n| err.contains(n)) {
            fails.push(format!(
                "case {i} {flags:?}: the error names none of {names:?}: {err}"
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).expect("read dir") {
        let p = e.expect("dir entry").path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// "the bench's `PACK_MIN`" and the `GLUON_POC_*` environment reads do not
/// survive.
#[test]
fn no_poc_switch_in_the_bench() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rs_files(&src, &mut files);
    assert!(!files.is_empty(), "no source under {}", src.display());
    let mut hits = Vec::new();
    for f in files {
        let text = fs::read_to_string(&f).expect("read source");
        for (n, line) in text.lines().enumerate() {
            if ["PACK_MIN", "GLUON_POC", "poc_"]
                .iter()
                .any(|p| line.contains(p))
            {
                hits.push(format!("{}:{}: {}", f.display(), n + 1, line.trim()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "experiment switches left:\n{}",
        hits.join("\n")
    );
}
