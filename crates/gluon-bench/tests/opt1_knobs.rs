//! Slice OPT1 (design 06 revision 7, §I.6 "The bench", §I.8 OPT1 "the
//! bench records every knob"): every layout and compression knob of §I.6
//! is a `gluon-bench` flag, is applied to the store, and is recorded in the
//! meta line of every run record (`load` and `run`).
//!
//! The flags (§I.6's list, plus the existing `--old-inline-max`) and the
//! `settings` entry of the meta line each one is recorded under (the
//! `Options` field's path; the existing entries keep their names):
//!
//! | Flag | Setting | Recorded value |
//! |---|---|---|
//! | `--value-layout runs\|interleaved` | `value_layout` | `runs`, `interleaved` |
//! | `--ilv-max-back N` | `ilv_max_back` | `N` under `interleaved` (4 when the flag is absent) |
//! | `--ilv-get-pages N` | `interleave_get_pages` | `N` |
//! | `--inline-value-max C` | `inline_value_max` | `C` |
//! | `--old-inline-max O` | `old_version_inline_max` | `O` |
//! | `--lean-pages on\|off` | `lean_pages` | `true`, `false` |
//! | `--key-page-share P` | `key_page_share` | `P` |
//! | `--codec none\|simdlz` | `compression.codec` | `none`, `simdlz` |
//! | `--bottommost-codec none\|simdlz` | `compression.bottommost_codec` | `none`, `simdlz` |
//! | `--min-value-bytes N` | `compression.min_value_bytes` | `N` |
//! | `--compression-threads N` | `compression.threads` | `N` |
//! | `--decoder-contexts N` | `compression.decoder_contexts` | `N` |
//!
//! Without a flag, each entry is present and records what the store ran
//! with (`Options::default()`'s value). `RunRecord` is frozen (its tests
//! do not let it grow), so the knobs live in the meta line that follows
//! each record, as every other engine setting does.
//!
//! The values not pinned here (the test-author's report lists them as
//! open): the spelling of `ilv_max_back` under `runs`, and of
//! `compression.bottommost_codec` when it is unset (= the same as
//! `codec`); the test checks only that the entries exist.
//!
//! Applied: a load under `--value-layout interleaved` writes ILV tables
//! (footer `ilv_map_pages > 0`) and one under `runs` none; the footer's
//! `inline_max` is `--inline-value-max`. Refused: an out-of-range or
//! unknown knob value fails the command (exit status not 0), naming the
//! flag or the field; nothing is clamped or wrapped (`--ilv-max-back 260`
//! is not 4). No POC switch: no `PACK_MIN`, `GLUON_POC` or `poc_` in
//! `crates/gluon-bench/src` (§I.6 R15: "the bench's `PACK_MIN`" does not
//! survive).
//!
//! Run: `scripts/heavy cargo test -p gluon-bench --release --test opt1_knobs`.

use std::env;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_bench::record::RunRecord;
use gluon_storage::Options;
use gluon_storage::compress::Codec;
use gluon_storage::db::ValueLayout;
use gluon_storage::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
use gluon_storage::table2::{Footer, parse_footer};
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
    "value_layout",
    "ilv_max_back",
    "interleave_get_pages",
    "inline_value_max",
    "old_version_inline_max",
    "lean_pages",
    "key_page_share",
    "compression.codec",
    "compression.bottommost_codec",
    "compression.min_value_bytes",
    "compression.threads",
    "compression.decoder_contexts",
];

/// A small data set: a few tables, values above every cutoff used here.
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

/// §I.6 "records every one in each run record": with no knob flag, every
/// entry is present in the load's and the run's meta lines and records
/// `Options::default()`.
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
    let layout = match o.value_layout {
        ValueLayout::Runs => "runs",
        ValueLayout::Interleaved { .. } => "interleaved",
    };
    let mut want = vec![
        ("value_layout", layout.to_owned()),
        ("interleave_get_pages", o.interleave_get_pages.to_string()),
        ("inline_value_max", o.inline_value_max.to_string()),
        (
            "old_version_inline_max",
            o.old_version_inline_max.to_string(),
        ),
        ("lean_pages", o.lean_pages.to_string()),
        ("key_page_share", o.key_page_share.to_string()),
        (
            "compression.codec",
            codec_name(o.compression.codec).to_owned(),
        ),
        (
            "compression.min_value_bytes",
            o.compression.min_value_bytes.to_string(),
        ),
        ("compression.threads", o.compression.threads.to_string()),
        (
            "compression.decoder_contexts",
            o.compression.decoder_contexts.to_string(),
        ),
    ];
    if let ValueLayout::Interleaved { max_back } = o.value_layout {
        want.push(("ilv_max_back", max_back.to_string()));
    }
    let ms = metas(&out);
    assert_eq!(ms.len(), 2, "a load and a run");
    let mut fails = Vec::new();
    for (i, m) in ms.iter().enumerate() {
        check_meta(m, &want, &format!("meta line {i} (defaults)"), &mut fails);
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// §I.6 "The bench takes the same knobs as flags ... and records every one
/// in each run record": a load and a run, each with every knob set away
/// from its default (and to different values), record each flag's value.
#[test]
fn every_knob_flag_is_recorded_in_every_run_record() {
    let t = TempDir::new("flags");
    let (out, d) = (t.path("out.jsonl"), t.path("data"));
    let load_knobs: &[&str] = &[
        "--value-layout",
        "interleaved",
        "--ilv-max-back",
        "7",
        "--ilv-get-pages",
        "5",
        "--inline-value-max",
        "1000",
        "--old-inline-max",
        "100",
        "--lean-pages",
        "on",
        "--key-page-share",
        "30",
        "--codec",
        "simdlz",
        "--bottommost-codec",
        "none",
        "--min-value-bytes",
        "256",
        "--compression-threads",
        "3",
        "--decoder-contexts",
        "6",
    ];
    let run_knobs: &[&str] = &[
        "--value-layout",
        "interleaved",
        "--ilv-max-back",
        "16",
        "--ilv-get-pages",
        "64",
        "--inline-value-max",
        "2048",
        "--old-inline-max",
        "0",
        "--lean-pages",
        "off",
        "--key-page-share",
        "100",
        "--codec",
        "none",
        "--bottommost-codec",
        "simdlz",
        "--min-value-bytes",
        "65536",
        "--compression-threads",
        "16",
        "--decoder-contexts",
        "64",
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
    // A third run: `--value-layout runs`, and `interleaved` with no
    // `--ilv-max-back` (§I.6's default `max_back`, 4).
    ok(&[
        "run",
        "readrandom",
        "--dir",
        &d,
        "--ops",
        "500",
        "--memtable-bytes",
        "256K",
        "--value-layout",
        "runs",
        "--out",
        &out,
    ]);
    ok(&[
        "run",
        "readrandom",
        "--dir",
        &d,
        "--ops",
        "500",
        "--memtable-bytes",
        "256K",
        "--value-layout",
        "interleaved",
        "--out",
        &out,
    ]);
    let s = |k: &'static str, v: &str| (k, v.to_owned());
    let want_load = [
        s("value_layout", "interleaved"),
        s("ilv_max_back", "7"),
        s("interleave_get_pages", "5"),
        s("inline_value_max", "1000"),
        s("old_version_inline_max", "100"),
        s("lean_pages", "true"),
        s("key_page_share", "30"),
        s("compression.codec", "simdlz"),
        s("compression.bottommost_codec", "none"),
        s("compression.min_value_bytes", "256"),
        s("compression.threads", "3"),
        s("compression.decoder_contexts", "6"),
    ];
    let want_run = [
        s("value_layout", "interleaved"),
        s("ilv_max_back", "16"),
        s("interleave_get_pages", "64"),
        s("inline_value_max", "2048"),
        s("old_version_inline_max", "0"),
        s("lean_pages", "false"),
        s("key_page_share", "100"),
        s("compression.codec", "none"),
        s("compression.bottommost_codec", "simdlz"),
        s("compression.min_value_bytes", "65536"),
        s("compression.threads", "16"),
        s("compression.decoder_contexts", "64"),
    ];
    let want_runs = [s("value_layout", "runs")];
    let want_ilv_default = [s("value_layout", "interleaved"), s("ilv_max_back", "4")];
    let ms = metas(&out);
    assert_eq!(ms.len(), 4, "a load and three runs");
    let mut fails = Vec::new();
    check_meta(&ms[0], &want_load, "load", &mut fails);
    check_meta(&ms[1], &want_run, "run 1", &mut fails);
    check_meta(
        &ms[2],
        &want_runs,
        "run 2 (--value-layout runs)",
        &mut fails,
    );
    check_meta(
        &ms[3],
        &want_ilv_default,
        "run 3 (--value-layout interleaved alone)",
        &mut fails,
    );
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

/// The flags are applied, not only recorded: `--value-layout` decides
/// whether the load's tables are ILV, and `--inline-value-max` is each
/// table's `inline_max`.
#[test]
fn layout_flags_are_applied_to_the_tables() {
    for (layout, ilv) in [("runs", false), ("interleaved", true)] {
        let t = TempDir::new(layout);
        let (out, d) = (t.path("out.jsonl"), t.path("data"));
        ok(&[
            &["load", "--dir", &d, "--out", &out][..],
            SMALL,
            &[
                "--value-layout",
                layout,
                "--inline-value-max",
                "1024",
                "--lean-pages",
                "on",
            ],
        ]
        .concat());
        let fs = footers(&Path::new(&d).join("db"));
        assert!(!fs.is_empty(), "{layout}: the load wrote no table");
        for (i, f) in fs.iter().enumerate() {
            assert_eq!(
                f.ilv_map_pages > 0,
                ilv,
                "{layout}: table {i}: ILV_TABLE (ilv_map_pages {})",
                f.ilv_map_pages
            );
            assert_eq!(f.inline_max, 1024, "{layout}: table {i}: inline_max");
        }
    }
}

/// Slice FLIP1: a load with no knob flag writes the default shape
/// (interleaved, `C` 1,024); the flags still select the one from before
/// the flip and the H1 benchmark's (runs, `C` 2,048, lean off, no codec);
/// and `--ilv-max-back` alone keeps the default layout.
#[test]
fn flags_select_the_shape_from_before_the_flip() {
    let old: &[&str] = &[
        "--value-layout",
        "runs",
        "--inline-value-max",
        "2048",
        "--lean-pages",
        "off",
        "--codec",
        "none",
    ];
    let back: &[&str] = &["--ilv-max-back", "7"];
    // The flags, then: ILV tables, `C`, and the recorded settings.
    type Case<'a> = (&'a [&'a str], bool, u16, [&'a str; 4]);
    let cases: [Case<'_>; 3] = [
        (&[], true, 1_024, ["interleaved", "4", "true", "simdlz"]),
        (back, true, 1_024, ["interleaved", "7", "true", "simdlz"]),
        (old, false, 2_048, ["runs", "none", "false", "none"]),
    ];
    for (flags, ilv, c, want) in cases {
        let t = TempDir::new("shape");
        let (out, d) = (t.path("out.jsonl"), t.path("data"));
        ok(&[&["load", "--dir", &d, "--out", &out][..], SMALL, flags].concat());
        let fs = footers(&Path::new(&d).join("db"));
        assert!(!fs.is_empty(), "{flags:?}: the load wrote no table");
        for f in &fs {
            assert_eq!(f.ilv_map_pages > 0, ilv, "{flags:?}: ILV_TABLE");
            assert_eq!(f.inline_max, c, "{flags:?}: inline_max");
        }
        let m = &metas(&out)[0];
        let keys = [
            "value_layout",
            "ilv_max_back",
            "lean_pages",
            "compression.codec",
        ];
        for (k, w) in keys.into_iter().zip(want) {
            assert_eq!(setting(m, k), Some(w), "{flags:?}: {k}");
        }
    }
}

/// An out-of-range or unknown knob value fails the command, naming the
/// flag or the field (§I.6 "Validation at open ... Nothing is clamped"):
/// the bench neither clamps nor wraps a value into range. A flag the bench
/// does not know ("unknown option") is not a refusal of its value.
#[test]
fn out_of_range_knob_flags_are_refused() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["--value-layout", "region"], &["--value-layout"]),
        (
            &["--value-layout", "interleaved", "--ilv-max-back", "0"],
            &["--ilv-max-back", "value_layout", "max_back"],
        ),
        (
            &["--value-layout", "interleaved", "--ilv-max-back", "17"],
            &["--ilv-max-back", "value_layout", "max_back"],
        ),
        (
            &["--value-layout", "interleaved", "--ilv-max-back", "260"],
            &["--ilv-max-back", "value_layout", "max_back"],
        ),
        (
            &["--value-layout", "runs", "--ilv-max-back", "4"],
            &["--ilv-max-back"],
        ),
        (
            &["--ilv-get-pages", "0"],
            &["--ilv-get-pages", "interleave_get_pages"],
        ),
        (
            &["--ilv-get-pages", "65"],
            &["--ilv-get-pages", "interleave_get_pages"],
        ),
        (
            &["--ilv-get-pages", "264"],
            &["--ilv-get-pages", "interleave_get_pages"],
        ),
        (
            &["--inline-value-max", "2049"],
            &["--inline-value-max", "inline_value_max"],
        ),
        (
            &["--key-page-share", "101"],
            &["--key-page-share", "key_page_share"],
        ),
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
        (
            &["--decoder-contexts", "0"],
            &["--decoder-contexts", "decoder_contexts"],
        ),
        (
            &["--decoder-contexts", "65"],
            &["--decoder-contexts", "decoder_contexts"],
        ),
        (
            &["--decoder-contexts", "321"],
            &["--decoder-contexts", "decoder_contexts"],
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

/// §I.6 R15: "the bench's `PACK_MIN`" and the `GLUON_POC_*` environment
/// reads do not survive.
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
    assert!(hits.is_empty(), "POC switches left:\n{}", hits.join("\n"));
}
