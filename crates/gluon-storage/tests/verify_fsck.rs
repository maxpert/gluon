//! Slice 059 §3 tests 9 and 5's `gluon-fsck` half
//! (`the design notes` §2.2): the built binary
//! (`CARGO_BIN_EXE_gluon-fsck`) on stores in `StdFs` directories under
//! `$TMPDIR` (the RAM disk):
//!
//! - exit 0 on a clean store, 1 on a corrupt one with the problem printed,
//!   2 on a directory that is not a store (and a missing path), with the
//!   open error printed;
//! - `--json` prints one JSON object (checked by a small parser here: no
//!   new dependency), with the same exit codes;
//! - it writes nothing: a hash of every file and the directory listing are
//!   the same before and after it, on a clean and on a corrupt store.

mod audit_util;
mod verify_util;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, OnceLock};

use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::page::PAGE_SIZE;

use verify_util::{build_store, key_page_near, table_where, tables};

const BIN: &str = env!("CARGO_BIN_EXE_gluon-fsck");

fn root() -> PathBuf {
    std::env::temp_dir().join(format!("gluon-verify-fsck-{}", std::process::id()))
}

/// The fixture store on disk, built once per run (`verify_util`'s).
fn base_store() -> &'static PathBuf {
    static BASE: OnceLock<PathBuf> = OnceLock::new();
    BASE.get_or_init(|| {
        let d = root().join("base");
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("test: create the base dir");
        build_store(Arc::new(StdFs), &d);
        d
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
        copy_tree(base_store(), &d);
        Store(d)
    }

    /// Flips one byte of a key page near 40% of an L1+ table; returns the
    /// table's file name.
    fn corrupt(&self) -> String {
        let f: Arc<dyn Fs> = Arc::new(StdFs);
        let ts = tables(&f, &self.0);
        let t = table_where(&ts, "L1+", |t| t.level > 0);
        let p = key_page_near(&t, 0.4);
        let mut b = fs::read(&t.path).expect("test: read the table");
        b[p as usize * PAGE_SIZE + 0x300] ^= 0x04;
        fs::write(&t.path, &b).expect("test: write the table");
        t.name
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fsck(dir: &Path, json: bool) -> Output {
    let mut c = Command::new(BIN);
    c.arg(dir);
    if json {
        c.arg("--json");
    }
    c.output().expect("test: run gluon-fsck")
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

// ───────────────────────────── a JSON checker ─────────────────────────────

/// A JSON value, as far as the tests need it.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Every string in the value, keys included.
    fn strings(&self, out: &mut Vec<String>) {
        match self {
            Json::Str(s) => out.push(s.clone()),
            Json::Arr(v) => v.iter().for_each(|x| x.strings(out)),
            Json::Obj(v) => {
                for (k, x) in v {
                    out.push(k.clone());
                    x.strings(out);
                }
            }
            _ => {}
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", c as char, self.at))
        }
    }

    fn lit(&mut self, s: &str, v: Json) -> Result<Json, String> {
        if self.b[self.at..].starts_with(s.as_bytes()) {
            self.at += s.len();
            Ok(v)
        } else {
            Err(format!("bad literal at {}", self.at))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Obj(v));
                }
                loop {
                    self.ws();
                    let k = match self.value()? {
                        Json::Str(s) => s,
                        x => return Err(format!("object key {x:?} is not a string")),
                    };
                    self.eat(b':')?;
                    let x = self.value()?;
                    v.push((k, x));
                    self.ws();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Obj(v));
                        }
                        _ => return Err(format!("expected , or }} at {}", self.at)),
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Arr(v));
                }
                loop {
                    v.push(self.value()?);
                    self.ws();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Arr(v));
                        }
                        _ => return Err(format!("expected , or ] at {}", self.at)),
                    }
                }
            }
            Some(b'"') => {
                self.at += 1;
                let mut s = Vec::new();
                loop {
                    let c = *self.b.get(self.at).ok_or("unterminated string")?;
                    self.at += 1;
                    match c {
                        b'"' => break,
                        b'\\' => {
                            let e = *self.b.get(self.at).ok_or("unterminated escape")?;
                            self.at += 1;
                            match e {
                                b'"' | b'\\' | b'/' => s.push(e),
                                b'b' => s.push(8),
                                b'f' => s.push(12),
                                b'n' => s.push(b'\n'),
                                b'r' => s.push(b'\r'),
                                b't' => s.push(b'\t'),
                                b'u' => {
                                    let h = self.b.get(self.at..self.at + 4).ok_or("short \\u")?;
                                    let h = std::str::from_utf8(h).map_err(|e| e.to_string())?;
                                    let cp =
                                        u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                                    self.at += 4;
                                    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                                    s.extend_from_slice(ch.to_string().as_bytes());
                                }
                                _ => return Err(format!("bad escape at {}", self.at)),
                            }
                        }
                        0..=0x1F => return Err(format!("control byte in a string at {}", self.at)),
                        _ => s.push(c),
                    }
                }
                String::from_utf8(s)
                    .map(Json::Str)
                    .map_err(|e| e.to_string())
            }
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'n') => self.lit("null", Json::Null),
            Some(c) if *c == b'-' || c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.b.len()
                    && matches!(
                        self.b[self.at],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.at += 1;
                }
                let t = std::str::from_utf8(&self.b[start..self.at]).map_err(|e| e.to_string())?;
                t.parse::<f64>()
                    .map(Json::Num)
                    .map_err(|e| format!("bad number {t:?}: {e}"))
            }
            other => Err(format!("unexpected {other:?} at {}", self.at)),
        }
    }
}

/// Parses `s` as exactly one JSON value.
fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: s.as_bytes(),
        at: 0,
    };
    let v = p.value()?;
    p.ws();
    if p.at != p.b.len() {
        return Err(format!("trailing bytes at {}", p.at));
    }
    Ok(v)
}

#[test]
fn json_checker_self_test() {
    let v = parse_json(r#" {"a": [1, -2.5e3, true, false, null, "x\"\u00e9"], "b": {}} "#).unwrap();
    let mut s = Vec::new();
    v.strings(&mut s);
    assert_eq!(s, vec!["a", "x\"é", "b"]);
    for bad in ["", "{", "{} {}", "{a:1}", "[1,]", "\"\n\""] {
        assert!(parse_json(bad).is_err(), "{bad:?} parsed");
    }
}

/// Asserts `o`'s stdout is one JSON object; returns it.
#[track_caller]
fn json_object(o: &Output) -> Json {
    let out = String::from_utf8(o.stdout.clone()).expect("stdout is UTF-8");
    match parse_json(&out) {
        Ok(v @ Json::Obj(_)) => v,
        Ok(v) => panic!("--json printed a {v:?}, not an object; {}", text(o)),
        Err(e) => panic!("--json output does not parse: {e}; {}", text(o)),
    }
}

// ───────────────────────────── test 9 ─────────────────────────────

#[test]
fn clean_store_exits_0() {
    let s = Store::new("clean");
    let o = fsck(&s.0, false);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
}

#[test]
fn corrupt_store_exits_1_and_prints_the_problem() {
    let s = Store::new("corrupt");
    let name = s.corrupt();
    let o = fsck(&s.0, false);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(
        out.contains(&name),
        "the problem's file {name} not printed; {}",
        text(&o)
    );
    assert!(
        out.to_lowercase().contains("checksum"),
        "the problem's kind not printed; {}",
        text(&o)
    );
}

#[test]
fn not_a_store_exits_2() {
    let empty = root().join("empty");
    let _ = fs::remove_dir_all(&empty);
    fs::create_dir_all(&empty).unwrap();
    fs::write(empty.join("notes.txt"), b"not a store").unwrap();
    for (what, d) in [
        ("a directory that is not a store", empty.clone()),
        ("a missing path", root().join("missing")),
    ] {
        for json in [false, true] {
            let o = fsck(&d, json);
            assert_eq!(
                o.status.code(),
                Some(2),
                "{what}, json {json}: {}",
                text(&o)
            );
            assert!(
                !o.stderr.is_empty() || !o.stdout.is_empty(),
                "{what}, json {json}: the open error is not printed; {}",
                text(&o)
            );
        }
    }
    let _ = fs::remove_dir_all(&empty);
}

#[test]
fn json_output_parses() {
    let s = Store::new("json-clean");
    let o = fsck(&s.0, true);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    json_object(&o);

    let c = Store::new("json-corrupt");
    let name = c.corrupt();
    let o = fsck(&c.0, true);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let v = json_object(&o);
    let mut strings = Vec::new();
    v.strings(&mut strings);
    assert!(
        strings.iter().any(|x| x.contains(&name)),
        "the problem's file {name} is not in the JSON; {}",
        text(&o)
    );
}

// ───────────────────────────── test 5 (gluon-fsck) ─────────────────────────────

#[test]
fn fsck_writes_nothing() {
    for corrupt in [false, true] {
        let s = Store::new(if corrupt { "ro-corrupt" } else { "ro-clean" });
        if corrupt {
            s.corrupt();
        }
        for json in [false, true] {
            let before = snapshot(&s.0);
            let o = fsck(&s.0, json);
            let after = snapshot(&s.0);
            assert_eq!(
                after.1,
                before.1,
                "corrupt {corrupt}, json {json}: listing; {}",
                text(&o)
            );
            assert_eq!(
                after.0,
                before.0,
                "corrupt {corrupt}, json {json}: files; {}",
                text(&o)
            );
        }
    }
}
