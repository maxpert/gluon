//! `gluon-fsck --repair [--dry-run] [--rebuild-manifest] [--json]`, the built
//! binary (`CARGO_BIN_EXE_gluon-fsck`) on copies of the fixture
//! (`repair_util`) in `StdFs` directories under `$TMPDIR`.
//!
//! - Exit 0 when nothing was lost (a clean store; `--rebuild-manifest` on
//!   a clean store too, with `manifest_rebuilt` and `leftover_risk` in the
//!   JSON), 1 when the repair succeeded with losses (a damaged frame), 2
//!   when it failed (the store is open in this process; a directory that
//!   is not a store), with the error printed (with `--json`, a JSON object
//!   with `error`). Also when another version wrote a table, with and without
//!   `--repair`: then no file is changed.
//! - `--json` prints one JSON object (the report's `to_json`), which
//!   parses and carries the report's fields.
//! - `--dry-run` writes nothing (a hash of every file and the listing are
//!   unchanged) and exits as the real run would.
//! - After a real `--repair`, the store opens and reads the model.
//! - `RepairReport::to_json` itself parses and matches the report.
//! - Plain `gluon-fsck` is unchanged (`tests/verify_fsck.rs`); here only a
//!   sanity check that it still exits 0 on a clean store.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, OnceLock};

use gluon_storage::Db;
use gluon_storage::fs::{Fs, StdFs};

use repair_util::json::{Json, parse_json};
use repair_util::named::{DamageKind, damage};
use repair_util::{Model, N, build_store, key, opts};

const BIN: &str = env!("CARGO_BIN_EXE_gluon-fsck");

fn root() -> PathBuf {
    std::env::temp_dir().join(format!("gluon-repair-fsck-{}", std::process::id()))
}

/// The fixture store on disk and its model, built once per run.
fn base_store() -> &'static (PathBuf, Model) {
    static BASE: OnceLock<(PathBuf, Model)> = OnceLock::new();
    BASE.get_or_init(|| {
        let d = root().join("base");
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("test: create the base dir");
        let m = build_store(Arc::new(StdFs), &d);
        (d, m)
    })
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("test: create_dir_all");
    for e in fs::read_dir(from).expect("test: read_dir") {
        let e = e.expect("test: dir entry");
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if e.file_type().expect("test: file type").is_dir() {
            copy_tree(&src, &dst);
        } else {
            fs::copy(&src, &dst).expect("test: copy");
        }
    }
}

/// A private copy of the fixture store, removed when dropped.
struct Store(PathBuf);

impl Store {
    fn new(name: &str) -> Store {
        let d = root().join(name);
        let _ = fs::remove_dir_all(&d);
        copy_tree(&base_store().0, &d);
        Store(d)
    }

    /// Flips a byte of the middle frame of an L1 table; returns the
    /// key indices of that frame.
    fn damage_frame(&self) -> Vec<u64> {
        let f: Arc<dyn Fs> = Arc::new(StdFs);
        let ts = verify_util::tables(&f, &self.0);
        let d = damage(&*f, &ts, DamageKind::Frame);
        d.unconstrained().into_iter().collect()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fsck(dir: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .arg(dir)
        .args(args)
        .output()
        .expect("test: run gluon-fsck")
}

fn text(o: &Output) -> String {
    format!(
        "exit {:?}\n--- stdout\n{}\n--- stderr\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// Every file under `dir` (path -> length and XXH3) and every directory.
fn snapshot(dir: &Path) -> (BTreeMap<PathBuf, (u64, u64)>, Vec<PathBuf>) {
    let mut files = BTreeMap::new();
    let mut dirs = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        dirs.push(d.clone());
        for e in fs::read_dir(&d).expect("test: read_dir") {
            let e = e.expect("test: dir entry");
            if e.file_type().expect("test: file type").is_dir() {
                stack.push(e.path());
            } else {
                let b = fs::read(e.path()).expect("test: read");
                files.insert(e.path(), (b.len() as u64, xxhash_rust::xxh3::xxh3_64(&b)));
            }
        }
    }
    dirs.sort();
    (files, dirs)
}

#[track_caller]
fn json_object(o: &Output) -> Json {
    let out = String::from_utf8(o.stdout.clone()).expect("stdout is UTF-8");
    match parse_json(out.trim()) {
        Ok(v @ Json::Obj(_)) => v,
        Ok(v) => panic!("--json printed a {v:?}, not an object; {}", text(o)),
        Err(e) => panic!("--json output does not parse: {e}; {}", text(o)),
    }
}

#[track_caller]
fn field_bool(v: &Json, k: &str, o: &Output) -> bool {
    v.get(k)
        .and_then(Json::as_bool)
        .unwrap_or_else(|| panic!("the JSON has no boolean {k:?}; {}", text(o)))
}

/// The report's fields the JSON must carry.
const FIELDS: [&str; 10] = [
    "manifest_rebuilt",
    "dry_run",
    "tables",
    "wal",
    "left_out",
    "possible_resurrection",
    "leftover_risk",
    "output_tables",
    "last_seq",
    "lost",
];

#[track_caller]
fn has_fields(v: &Json, o: &Output) {
    for f in FIELDS {
        assert!(v.get(f).is_some(), "the JSON has no {f:?}; {}", text(o));
    }
}

/// The repaired store opens and every key outside `skip` reads the model.
fn reads_model(d: &Path, skip: &[u64]) {
    let m = &base_store().1;
    let db = Db::open(Arc::new(StdFs), d, opts())
        .unwrap_or_else(|e| panic!("{}: open after repair: {e}", d.display()));
    for i in (0..N).filter(|i| !skip.contains(i)) {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{}: get {i}: {e}", d.display()));
        assert!(
            got == m.get(&i).cloned().flatten(),
            "{}: key {i} reads wrong after repair",
            d.display()
        );
    }
    db.close().expect("test: close");
}

#[test]
fn json_checker_self_test() {
    repair_util::json::self_test();
}

#[test]
fn clean_store_exits_0() {
    let s = Store::new("clean");
    let o = fsck(&s.0, &["--repair"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    reads_model(&s.0, &[]);
    let o = fsck(&s.0, &[]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "plain fsck after repair: {}",
        text(&o)
    );
}

#[test]
fn damaged_store_exits_1() {
    let s = Store::new("damaged");
    let skip = s.damage_frame();
    let o = fsck(&s.0, &["--repair"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    reads_model(&s.0, &skip);
}

#[test]
fn json_report_parses() {
    let s = Store::new("json");
    s.damage_frame();
    let o = fsck(&s.0, &["--repair", "--json"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let v = json_object(&o);
    has_fields(&v, &o);
    assert!(field_bool(&v, "lost", &o), "lost; {}", text(&o));
    assert!(!field_bool(&v, "dry_run", &o), "dry_run; {}", text(&o));
    assert!(!field_bool(&v, "manifest_rebuilt", &o), "{}", text(&o));
    assert!(!field_bool(&v, "leftover_risk", &o), "{}", text(&o));
    let res = v
        .get("possible_resurrection")
        .and_then(Json::as_arr)
        .unwrap_or_else(|| panic!("possible_resurrection is not an array; {}", text(&o)));
    assert!(
        !res.is_empty(),
        "possible_resurrection is empty; {}",
        text(&o)
    );
    let tables = v
        .get("tables")
        .and_then(Json::as_arr)
        .unwrap_or_else(|| panic!("tables is not an array; {}", text(&o)));
    assert!(!tables.is_empty(), "no tables; {}", text(&o));
}

#[test]
fn dry_run_writes_nothing() {
    let s = Store::new("dry");
    s.damage_frame();
    let before = snapshot(&s.0);
    let o = fsck(&s.0, &["--repair", "--dry-run", "--json"]);
    let after = snapshot(&s.0);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert_eq!(
        after.1,
        before.1,
        "the dry run changed the listing; {}",
        text(&o)
    );
    assert_eq!(
        after.0,
        before.0,
        "the dry run changed a file; {}",
        text(&o)
    );
    let v = json_object(&o);
    has_fields(&v, &o);
    assert!(field_bool(&v, "dry_run", &o), "dry_run; {}", text(&o));
}

#[test]
fn rebuild_manifest_exits_0() {
    let s = Store::new("rebuild");
    let o = fsck(&s.0, &["--repair", "--rebuild-manifest", "--json"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let v = json_object(&o);
    has_fields(&v, &o);
    assert!(field_bool(&v, "manifest_rebuilt", &o), "{}", text(&o));
    assert!(field_bool(&v, "leftover_risk", &o), "{}", text(&o));
    assert!(!field_bool(&v, "lost", &o), "{}", text(&o));
    reads_model(&s.0, &[]);
}

/// A table whose footer verifies and has a lower or a higher version number than this
/// build's: the program names the file, and leaves every file as it was.
#[test]
fn a_table_of_another_version_exits_2() {
    const VERSION_AT: usize = 0x08;
    let f: Arc<dyn Fs> = Arc::new(StdFs);
    for newer in [false, true] {
        let s = Store::new(if newer { "newer" } else { "older" });
        let ts = verify_util::tables(&f, &s.0);
        let t = verify_util::table_where(&ts, "L1+", |t| t.level > 0);
        let mut b = t.bytes.clone();
        let at = b.len() - 4096;
        let known = b[at + VERSION_AT];
        b[at + VERSION_AT] = if newer { known + 1 } else { known - 1 };
        verify_util::reseal(&mut b[at..], t.identity().seed());
        fs::write(&t.path, &b).expect("test: write the table");
        let before = snapshot(&s.0);
        for args in [
            &[][..],
            &["--json"],
            &["--repair"],
            &["--repair", "--dry-run"],
            &["--repair", "--rebuild-manifest"],
        ] {
            let o = fsck(&s.0, args);
            let what = format!("newer {newer}, {args:?}: {}", text(&o));
            assert_eq!(o.status.code(), Some(2), "{what}");
            assert!(
                what.contains(&t.name) && what.contains("version"),
                "the refusal is not printed: {what}"
            );
            assert_eq!(snapshot(&s.0), before, "the store changed: {what}");
        }
    }
}

#[test]
fn failure_exits_2() {
    // The store is open in this process.
    let s = Store::new("busy");
    let db = Db::open(Arc::new(StdFs), &s.0, opts()).expect("test: open");
    for json in [false, true] {
        let before = snapshot(&s.0);
        let args: &[&str] = if json {
            &["--repair", "--json"]
        } else {
            &["--repair"]
        };
        let o = fsck(&s.0, args);
        assert_eq!(
            o.status.code(),
            Some(2),
            "open store, json {json}: {}",
            text(&o)
        );
        assert!(
            !o.stderr.is_empty() || !o.stdout.is_empty(),
            "open store, json {json}: the error is not printed; {}",
            text(&o)
        );
        if json {
            let v = json_object(&o);
            assert!(
                v.get("error").is_some(),
                "no \"error\" in the JSON; {}",
                text(&o)
            );
        }
        assert_eq!(
            snapshot(&s.0),
            before,
            "a failed repair changed the store; {}",
            text(&o)
        );
    }
    db.close().expect("test: close");

    // A directory that is not a store.
    let empty = root().join("empty");
    let _ = fs::remove_dir_all(&empty);
    fs::create_dir_all(&empty).unwrap();
    fs::write(empty.join("notes.txt"), b"not a store").unwrap();
    let o = fsck(&empty, &["--repair"]);
    assert_eq!(o.status.code(), Some(2), "not a store: {}", text(&o));
    let _ = fs::remove_dir_all(&empty);
}

#[test]
fn report_to_json_parses_and_matches() {
    let sim = repair_util::fresh();
    let ts = repair_util::sim_tables(&sim);
    damage(&sim, &ts, DamageKind::Frame);
    let r = repair_util::run_repair(&sim, &repair_util::ropts(), "to_json");
    let s = r.to_json();
    let v = match parse_json(&s) {
        Ok(v @ Json::Obj(_)) => v,
        other => panic!("to_json is not one JSON object: {other:?}\n{s}"),
    };
    let b = |k: &str| v.get(k).and_then(Json::as_bool);
    let n = |k: &str| v.get(k).and_then(Json::as_num);
    assert_eq!(b("manifest_rebuilt"), Some(r.manifest_rebuilt), "{s}");
    assert_eq!(b("dry_run"), Some(r.dry_run), "{s}");
    assert_eq!(b("leftover_risk"), Some(r.leftover_risk), "{s}");
    assert_eq!(b("lost"), Some(r.lost()), "{s}");
    assert_eq!(n("last_seq"), Some(r.last_seq as f64), "{s}");
    let tables = v.get("tables").and_then(Json::as_arr).expect("tables");
    assert_eq!(tables.len(), r.tables.len(), "{s}");
    for (j, t) in tables.iter().zip(&r.tables) {
        assert_eq!(
            j.get("number").and_then(Json::as_num),
            Some(t.number as f64),
            "{s}"
        );
        assert_eq!(
            j.get("entries_recovered").and_then(Json::as_num),
            Some(t.entries_recovered as f64),
            "{s}"
        );
        assert_eq!(
            j.get("values_lost").and_then(Json::as_num),
            Some(t.values_lost as f64),
            "{s}"
        );
    }
    let outs = v
        .get("output_tables")
        .and_then(Json::as_arr)
        .expect("output_tables");
    assert_eq!(outs.len(), r.output_tables.len(), "{s}");
    let res = v
        .get("possible_resurrection")
        .and_then(Json::as_arr)
        .expect("possible_resurrection");
    assert_eq!(res.len(), r.possible_resurrection.len(), "{s}");
    // Key bounds are lowercase hex strings.
    for (j, kr) in res.iter().zip(&r.possible_resurrection) {
        let hex = |b: &Option<Vec<u8>>| match b {
            Some(b) => Json::Str(b.iter().map(|x| format!("{x:02x}")).collect()),
            None => Json::Null,
        };
        assert_eq!(j.get("lower"), Some(&hex(&kr.lower)), "{s}");
        assert_eq!(j.get("upper"), Some(&hex(&kr.upper)), "{s}");
    }
    let wal = v.get("wal").expect("wal");
    assert_eq!(
        wal.get("records_merged").and_then(Json::as_num),
        Some(r.wal.records_merged as f64),
        "{s}"
    );
}
