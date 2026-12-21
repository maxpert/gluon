//! Slices IL9+IL10 (design 06 revision 7, §I.5.2): `gluon-fsck` on an ILV
//! store prints the new counts and each problem's rule. The built binary
//! (`CARGO_BIN_EXE_gluon-fsck`) runs on the shared fixture
//! (`tests/ilv_verify_util`) written to a `StdFs` directory under
//! `$TMPDIR` (the RAM disk).
//!
//! The interface this red commit fixes (the spec names the counts, not
//! their spelling):
//!
//! - **Text:** one line per table, `table <file> ilv|runs key_pages=N
//!   value_pages=N shared_pages=N padded_bytes=N map_pages=N` (the tokens
//!   in any order on the line); each problem line carries the rule (`I5`).
//! - **JSON:** `table_reports`, one object per table with the keys `file`,
//!   `ilv`, `key_pages`, `value_pages`, `shared_pages`, `padded_bytes`,
//!   `map_pages`; each problem object gains `rule` (`"I5"`, or `null`),
//!   `key_page` and `page` (numbers, or `null`).
//! - Exit codes unchanged: 0 clean, 1 problems.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_fsck`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod ilv_verify_util;
mod verify_util;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use gluon_storage::fs::{Fs, StdFs};

use ilv_verify_util::*;

const BIN: &str = env!("CARGO_BIN_EXE_gluon-fsck");

/// A fresh shared fixture in `$TMPDIR`, removed when dropped.
struct Store {
    dir: PathBuf,
    table: PathBuf,
    name: String,
}

impl Store {
    fn new(tag: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("gluon-ilv-fsck-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("test: create the store dir");
        let sfs: Arc<dyn Fs> = Arc::new(StdFs);
        build_shared_on(Arc::clone(&sfs), &dir);
        let ts = verify_util::tables(&sfs, &dir);
        assert_eq!(ts.len(), 1, "fixture: one table");
        check_shared_layout(&ts[0]);
        Store {
            dir,
            table: ts[0].path.clone(),
            name: ts[0].name.clone(),
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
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

// ───────────────────────────── a small JSON reader ─────────────────────────────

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
    fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(kk, _)| kk == k).map(|(_, x)| x),
            _ => None,
        }
    }
}

struct P<'a> {
    b: &'a [u8],
    at: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.at < self.b.len() && self.b[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        let c = *self.b.get(self.at).ok_or("end of input")?;
        match c {
            b'{' => {
                self.at += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.at) == Some(&b'}') {
                        self.at += 1;
                        return Ok(Json::Obj(v));
                    }
                    if !v.is_empty() {
                        self.expect(b',')?;
                    }
                    let Json::Str(k) = self.value()? else {
                        return Err(format!("a key at {}", self.at));
                    };
                    self.expect(b':')?;
                    v.push((k, self.value()?));
                }
            }
            b'[' => {
                self.at += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.at) == Some(&b']') {
                        self.at += 1;
                        return Ok(Json::Arr(v));
                    }
                    if !v.is_empty() {
                        self.expect(b',')?;
                    }
                    v.push(self.value()?);
                }
            }
            b'"' => {
                self.at += 1;
                let mut s = String::new();
                loop {
                    let c = *self.b.get(self.at).ok_or("unterminated string")?;
                    self.at += 1;
                    match c {
                        b'"' => return Ok(Json::Str(s)),
                        b'\\' => {
                            let e = *self.b.get(self.at).ok_or("bad escape")?;
                            self.at += 1;
                            match e {
                                b'u' => {
                                    let h = std::str::from_utf8(&self.b[self.at..self.at + 4])
                                        .map_err(|e| e.to_string())?;
                                    let n =
                                        u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                                    s.push(char::from_u32(n).unwrap_or('?'));
                                    self.at += 4;
                                }
                                b'n' => s.push('\n'),
                                b't' => s.push('\t'),
                                b'r' => s.push('\r'),
                                c => s.push(c as char),
                            }
                        }
                        c => s.push(c as char),
                    }
                }
            }
            b't' | b'f' | b'n' => {
                for (lit, v) in [
                    ("true", Json::Bool(true)),
                    ("false", Json::Bool(false)),
                    ("null", Json::Null),
                ] {
                    if self.b[self.at..].starts_with(lit.as_bytes()) {
                        self.at += lit.len();
                        return Ok(v);
                    }
                }
                Err(format!("a literal at {}", self.at))
            }
            _ => {
                let start = self.at;
                while self.at < self.b.len()
                    && matches!(
                        self.b[self.at],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.at += 1;
                }
                std::str::from_utf8(&self.b[start..self.at])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .map(Json::Num)
                    .ok_or_else(|| format!("a number at {start}"))
            }
        }
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", c as char, self.at))
        }
    }
}

fn parse(o: &Output) -> Json {
    let mut p = P {
        b: &o.stdout,
        at: 0,
    };
    let v = p
        .value()
        .unwrap_or_else(|e| panic!("the JSON does not parse ({e}); {}", text(o)));
    p.ws();
    assert_eq!(
        p.at,
        p.b.len(),
        "trailing bytes after the JSON; {}",
        text(o)
    );
    v
}

fn num(v: Option<&Json>) -> Option<u64> {
    match v {
        Some(Json::Num(n)) => Some(*n as u64),
        _ => None,
    }
}

// ───────────────────────────── the tests ─────────────────────────────

/// A clean ILV store: exit 0; the text and the JSON carry the table's
/// counts (§I.5.1 item 7), the reference reader's.
#[test]
fn clean_ilv_store_prints_its_counts() {
    let s = Store::new("clean");
    let sfs: Arc<dyn Fs> = Arc::new(StdFs);
    let t = verify_util::tables(&sfs, &s.dir).remove(0);
    let w = want_report(&t);
    let o = fsck(&s.dir, false);
    assert_eq!(o.status.code(), Some(0), "clean: {}", text(&o));
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    let tokens = [
        format!("key_pages={}", w.key_pages),
        format!("value_pages={}", w.value_pages),
        format!("shared_pages={}", w.shared_pages),
        format!("padded_bytes={}", w.padded_bytes),
        format!("map_pages={}", w.map_pages),
    ];
    let line = out
        .lines()
        .find(|l| {
            let ws: Vec<&str> = l.split_whitespace().collect();
            ws.first() == Some(&"table") && ws.contains(&s.name.as_str()) && ws.contains(&"ilv")
        })
        .unwrap_or_else(|| panic!("no `table {} ilv ...` line; {}", s.name, text(&o)));
    for tok in &tokens {
        assert!(
            line.split_whitespace().any(|x| x == tok),
            "the table line lacks {tok}: {line:?}; {}",
            text(&o)
        );
    }

    let o = fsck(&s.dir, true);
    assert_eq!(o.status.code(), Some(0), "clean --json: {}", text(&o));
    let j = parse(&o);
    let Some(Json::Arr(reps)) = j.get("table_reports") else {
        panic!("no table_reports array; {}", text(&o));
    };
    let rep = reps
        .iter()
        .find(|x| matches!(x.get("file"), Some(Json::Str(f)) if f.ends_with(&s.name)))
        .unwrap_or_else(|| panic!("no table report for {}; {}", s.name, text(&o)));
    assert_eq!(rep.get("ilv"), Some(&Json::Bool(true)), "ilv; {}", text(&o));
    for (k, v) in [
        ("key_pages", w.key_pages),
        ("value_pages", w.value_pages),
        ("shared_pages", w.shared_pages),
        ("padded_bytes", w.padded_bytes),
        ("map_pages", w.map_pages),
    ] {
        assert_eq!(num(rep.get(k)), Some(v), "{k}; {}", text(&o));
    }
}

/// The page shared by 5 key pages damaged: exit 1; the text's problem line
/// names I5 and the table; the JSON problem has `rule` "I5", `key_page` 0
/// (the first covering key page) and `page` 2.
#[test]
fn damaged_shared_page_prints_its_rule() {
    let s = Store::new("i5");
    let mut b = fs::read(&s.table).expect("test: read the table");
    b[PAGE_5 as usize * 4096 + 100] ^= 0x10;
    fs::write(&s.table, &b).expect("test: write the table");

    let o = fsck(&s.dir, false);
    assert_eq!(o.status.code(), Some(1), "damaged: {}", text(&o));
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        out.lines().any(|l| l.starts_with("problem:")
            && l.contains(&s.name)
            && l.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| w == "I5")),
        "no problem line naming I5 for {}; {}",
        s.name,
        text(&o)
    );

    let o = fsck(&s.dir, true);
    assert_eq!(o.status.code(), Some(1), "damaged --json: {}", text(&o));
    let j = parse(&o);
    let Some(Json::Arr(ps)) = j.get("problems") else {
        panic!("no problems array; {}", text(&o));
    };
    assert_eq!(ps.len(), 1, "one problem; {}", text(&o));
    let p = &ps[0];
    assert_eq!(
        p.get("rule"),
        Some(&Json::Str("I5".into())),
        "rule; {}",
        text(&o)
    );
    assert_eq!(
        num(p.get("key_page")),
        Some(u64::from(SHARERS_5[0])),
        "key_page; {}",
        text(&o)
    );
    assert_eq!(
        num(p.get("page")),
        Some(u64::from(PAGE_5)),
        "page; {}",
        text(&o)
    );
}
