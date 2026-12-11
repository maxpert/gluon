//! Slice 016, review finding L1: a stronger source check than
//! `memtable_prefix_norefcount.rs` that a lookup or range step writes no
//! shared reference count (requirement 2).
//!
//! What it adds:
//!
//! - **Entry pinning.** `base::Entry::pin()` turns a guard-scoped entry into
//!   a counted `RefEntry`. In `src/memtable.rs` and `src/memtable/`, every
//!   call of a function or method named `pin` must be the epoch's own:
//!   `epoch::pin()` or `crossbeam_epoch::pin()`. A method call (`.pin()`,
//!   with any spacing) and any other path (`Entry::pin(&e)`, `base::Entry::
//!   pin`) are rejected, and so is naming `RefEntry` at all.
//! - **Counted maps anywhere.** `SkipMap` and `SkipSet` are rejected across
//!   all of `src/`, test modules included, not only the memtable.
//! - **A real lexer.** Comments are stripped by a small Rust lexer that
//!   knows string literals (with escapes), raw strings (`r#"..."#`), byte
//!   strings, char literals and lifetimes, and nested block comments, so a
//!   `//` or `/*` inside a string cannot hide the code after it. String and
//!   char literal contents are blanked too, so text inside a string is
//!   never mistaken for code.
//!
//! The planted-mutation tests at the end show the check catches the
//! patterns it targets, in particular `lower_bound(..)?.pin()?` added to a
//! copy of the real memtable source.

use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

/// `src` with comments removed (each replaced by one space, newlines kept so
/// line numbers survive) and the contents of string, byte-string, raw-string
/// and char literals blanked (the delimiters stay). Unterminated literals or
/// comments run to the end of the input.
fn code_only(src: &str) -> String {
    let c: Vec<char> = src.chars().collect();
    let n = c.len();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    // Keeps newlines from skipped text so line numbers stay right.
    let keep_newlines = |out: &mut String, s: &[char]| {
        for &ch in s {
            if ch == '\n' {
                out.push('\n');
            }
        }
    };
    while i < n {
        let ch = c[i];
        let next = c.get(i + 1).copied();
        // Line comment.
        if ch == '/' && next == Some('/') {
            while i < n && c[i] != '\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Block comment, nesting as Rust's do.
        if ch == '/' && next == Some('*') {
            let start = i;
            let mut depth = 0usize;
            while i < n {
                if c[i] == '/' && c.get(i + 1) == Some(&'*') {
                    depth += 1;
                    i += 2;
                } else if c[i] == '*' && c.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            keep_newlines(&mut out, &c[start..i.min(n)]);
            continue;
        }
        // Raw strings: r"..", r#".."#, br"..", br#".."# (not part of an
        // identifier such as `for` or `bar`).
        let ident_before = i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_');
        if !ident_before && (ch == 'r' || (ch == 'b' && next == Some('r'))) {
            let mut j = if ch == 'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < n && c[j] == '#' {
                hashes += 1;
                j += 1;
            }
            if j < n && c[j] == '"' {
                let start = j + 1;
                let mut k = start;
                let end = loop {
                    if k >= n {
                        break n;
                    }
                    if c[k] == '"' && (0..hashes).all(|h| c.get(k + 1 + h) == Some(&'#')) {
                        break k;
                    }
                    k += 1;
                };
                out.push_str("r\"");
                keep_newlines(&mut out, &c[start..end]);
                out.push('"');
                i = (end + 1 + hashes).min(n);
                continue;
            }
        }
        // Strings and byte strings, with escapes.
        if ch == '"' {
            let start = i + 1;
            let mut k = start;
            while k < n && c[k] != '"' {
                if c[k] == '\\' {
                    k += 1;
                }
                k += 1;
            }
            out.push('"');
            keep_newlines(&mut out, &c[start..k.min(n)]);
            out.push('"');
            i = (k + 1).min(n);
            continue;
        }
        // Char literals ('x', '\n', '\'', '\u{..}') versus lifetimes ('a).
        if ch == '\'' {
            if next == Some('\\') {
                let mut k = i + 2;
                // The escaped character, then up to the closing quote.
                k += 1;
                while k < n && c[k] != '\'' {
                    k += 1;
                }
                out.push_str("''");
                i = (k + 1).min(n);
                continue;
            }
            if c.get(i + 2) == Some(&'\'') {
                out.push_str("''");
                i += 3;
                continue;
            }
            // A lifetime or label: keep it as code.
        }
        out.push(ch);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

fn is_ident(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Byte offsets of `word` in `s` as a whole identifier.
fn find_word(s: &str, word: &str) -> Vec<usize> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(p) = s[from..].find(word) {
        let at = from + p;
        let before = s[..at].chars().next_back();
        let after = s[at + word.len()..].chars().next();
        if !before.is_some_and(is_ident) && !after.is_some_and(is_ident) {
            found.push(at);
        }
        from = at + word.len();
    }
    found
}

fn line_of(s: &str, at: usize) -> usize {
    s[..at].matches('\n').count() + 1
}

/// Every use of `pin` in `code` (already passed through [`code_only`])
/// that is not a call of `epoch::pin` or `crossbeam_epoch::pin`, and every
/// mention of `RefEntry`.
fn entry_pin_uses(code: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for at in find_word(code, "pin") {
        // Walking back from `pin` over whitespace: it must be `::`, then
        // the identifier `epoch` or `crossbeam_epoch`, and that identifier
        // must not itself be part of a longer path or a method receiver.
        let before = code[..at].trim_end();
        let ok = before.strip_suffix("::").is_some_and(|rest| {
            let rest = rest.trim_end();
            let start = rest
                .char_indices()
                .rev()
                .take_while(|&(_, c)| is_ident(c))
                .last()
                .map_or(rest.len(), |(i, _)| i);
            let seg = &rest[start..];
            let prev = rest[..start].trim_end().chars().next_back();
            // `seg` already holds every identifier character before `::`,
            // so only a path or field separator can extend it.
            (seg == "epoch" || seg == "crossbeam_epoch")
                && !prev.is_some_and(|c| c == ':' || c == '.')
        });
        if !ok {
            bad.push(format!(
                "line {}: `pin` that is not `epoch::pin`",
                line_of(code, at)
            ));
        }
    }
    for at in find_word(code, "RefEntry") {
        bad.push(format!("line {}: `RefEntry` named", line_of(code, at)));
    }
    bad
}

/// Every mention of `SkipMap` or `SkipSet` in `code`.
fn counted_map_uses(code: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for word in ["SkipMap", "SkipSet"] {
        for at in find_word(code, word) {
            bad.push(format!("line {}: `{word}`", line_of(code, at)));
        }
    }
    bad
}

/// Every `.rs` file under `dir`, recursively, sorted.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.expect("read_dir entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn memtable_files() -> Vec<PathBuf> {
    let src = src_dir();
    let mut files = vec![src.join("memtable.rs")];
    let dir = src.join("memtable");
    if dir.is_dir() {
        rust_files(&dir, &mut files);
    }
    files
}

fn read(p: &Path) -> String {
    fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

// ---------------------------------------------------------------------------
// The checks on the real source
// ---------------------------------------------------------------------------

#[test]
fn memtable_pins_only_the_epoch_never_an_entry() {
    let mut found = Vec::new();
    for f in memtable_files() {
        for b in entry_pin_uses(&code_only(&read(&f))) {
            found.push(format!("{}: {b}", f.display()));
        }
    }
    assert!(
        found.is_empty(),
        "the memtable pins a skiplist entry (a counted `RefEntry`) or names \
         `RefEntry`; reads must stay guard-scoped:\n{}",
        found.join("\n")
    );
}

#[test]
fn no_counted_skiplist_map_anywhere_in_src() {
    let mut files = Vec::new();
    rust_files(&src_dir(), &mut files);
    assert!(files.len() > 5, "found only {} source files", files.len());
    let mut found = Vec::new();
    for f in &files {
        for b in counted_map_uses(&code_only(&read(f))) {
            found.push(format!("{}: {b}", f.display()));
        }
    }
    assert!(
        found.is_empty(),
        "`SkipMap` or `SkipSet` (which count every entry they hand out) is used in src/:\n{}",
        found.join("\n")
    );
}

/// The real memtable does pin the epoch, so the allow-list is exercised,
/// not vacuous.
#[test]
fn memtable_source_calls_epoch_pin() {
    let code = code_only(&read(&src_dir().join("memtable.rs")));
    assert!(
        !find_word(&code, "pin").is_empty(),
        "expected `epoch::pin()` calls in memtable.rs"
    );
}

// ---------------------------------------------------------------------------
// The lexer
// ---------------------------------------------------------------------------

#[test]
fn lexer_strips_comments_and_blanks_literals() {
    let src = r##"a // SkipMap
/// doc SkipMap
b /* SkipMap /* nested */ still SkipMap */ c
//! x
d "SkipMap // not a comment" e
f r#"raw "// SkipMap" text"# g
h b"bytes // SkipMap" i br"raw bytes // x" j
k '"' l '\'' m '\\' n 'x' o <'a> p 'label: loop {}
q "esc \" // SkipMap" r
"##;
    let got = code_only(src);
    assert!(!got.contains("SkipMap"), "{got:?}");
    assert!(!got.contains("nested"), "{got:?}");
    assert!(!got.contains("still"), "{got:?}");
    for code in [
        "a ",
        "b ",
        " c",
        "d ",
        " e",
        "f ",
        " g",
        "h ",
        " i",
        " j",
        "k ",
        " l",
        " m",
        " n",
        " o",
        "<'a>",
        " p",
        "'label: loop",
        "q ",
        " r",
    ] {
        assert!(got.contains(code), "{got:?} lost {code:?}");
    }
    assert_eq!(
        got.lines().count(),
        src.lines().count(),
        "line count changed: {got:?}"
    );
}

/// The frozen check's weak spot: a `//` inside a string hid the rest of
/// the line. Here it does not.
#[test]
fn slash_slash_in_a_string_does_not_hide_code() {
    let src = "let s = \"http://x\"; let m = SkipMap::new(); let e = x.pin();\n";
    let code = code_only(src);
    assert_eq!(counted_map_uses(&code).len(), 1, "{code:?}");
    assert_eq!(entry_pin_uses(&code).len(), 1, "{code:?}");
}

// ---------------------------------------------------------------------------
// Planted mutations
// ---------------------------------------------------------------------------

#[test]
fn epoch_pin_forms_are_allowed() {
    for ok in [
        "let g = &epoch::pin();",
        "let g = &epoch :: pin ();",
        "let g = crossbeam_epoch::pin();",
        "use crossbeam_epoch::pin;",
        "let g = &epoch::pin(); // e.pin()",
        "let s = \".pin()\";",
    ] {
        let bad = entry_pin_uses(&code_only(ok));
        assert!(bad.is_empty(), "{ok:?} flagged: {bad:?}");
    }
}

#[test]
fn entry_pin_forms_are_caught() {
    for planted in [
        "let e = m.lower_bound(Bound::Included(p), g)?.pin()?;",
        "let e = e . pin ();",
        "let e = e\n    .pin()\n    .unwrap();",
        "let e = base::Entry::pin(&e);",
        "let e = Entry::pin(&e);",
        "let f = base::Entry::<K, V>::pin;",
        "let s = \"//\"; let e = x.pin();",
        "let e: RefEntry<'_, K, V> = x;",
        "let e = not_epoch::pin();",
        "let e = my.epoch::pin();",
    ] {
        let bad = entry_pin_uses(&code_only(planted));
        assert!(!bad.is_empty(), "{planted:?} was not caught");
    }
}

/// A copy of the real `memtable.rs` with `get`'s seek turned into
/// `lower_bound(..)?.pin()?` is caught, while the real file passes.
#[test]
fn planted_pin_in_a_copy_of_the_memtable_is_caught() {
    let real = read(&src_dir().join("memtable.rs"));
    assert!(entry_pin_uses(&code_only(&real)).is_empty());

    let anchor = "self.map.lower_bound(Bound::Included(probe), guard)?;";
    assert_eq!(
        real.matches(anchor).count(),
        1,
        "the seek in `get` moved; update this test's anchor"
    );
    let planted = real.replace(
        anchor,
        "self.map.lower_bound(Bound::Included(probe), guard)?.pin()?;",
    );
    let bad = entry_pin_uses(&code_only(&planted));
    assert_eq!(
        bad.len(),
        1,
        "planted `.pin()` not caught exactly once: {bad:?}"
    );

    // The same plant hidden behind a string holding `//` on the line.
    let planted = real.replace(
        anchor,
        "self.map.lower_bound(Bound::Included(probe), guard)?; let _s = \"//\"; let e = e.pin()?;",
    );
    assert_eq!(entry_pin_uses(&code_only(&planted)).len(), 1);
}

#[test]
fn planted_skipmap_anywhere_in_src_is_caught() {
    for planted in [
        "use crossbeam_skiplist::SkipMap;",
        "let s: crossbeam_skiplist::SkipSet<u8> = Default::default();",
        "let x = \"/*\"; type M = SkipMap<u8, u8>; // */",
    ] {
        assert!(
            !counted_map_uses(&code_only(planted)).is_empty(),
            "{planted:?} was not caught"
        );
    }
    assert!(counted_map_uses(&code_only("let s = \"SkipMap\"; // SkipSet")).is_empty());
}
