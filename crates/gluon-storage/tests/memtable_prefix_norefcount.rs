//! Slice 016, requirement 2 (`the design notes`):
//! a lookup or a range step writes no shared reference count.
//!
//! # Why this is a source check
//!
//! The reference count lives inside `crossbeam_skiplist`: `SkipMap` (and
//! `SkipSet`) hand out entries that increment a per-node count, and so do
//! `base::SkipList`'s `ref_iter`, `ref_range` and their `RefIter` and
//! `RefRange` types. The public memtable API returns owned copies either
//! way, so no behaviour differs and a test cannot count those atomic writes
//! without patching the dependency. What a test can see is which API the
//! memtable's source uses, so this test reads `src/memtable.rs` and every
//! non-test `.rs` file under `src/memtable/` (comments stripped) and fails
//! if a reference-counting API appears.
//!
//! The performance side is the hot-key microbenchmark in
//! `memtable_prefix_bench.rs` (ignored; not a gate): with a count per
//! node, gets of one key from several threads contend on its cache line.
//!
//! What this cannot see: `base::Entry::pin()` (which makes a counted
//! `RefEntry`), because `pin` is also the name of `crossbeam_epoch::pin`,
//! which a guard-based read needs. `RefEntry` itself is allowed, because
//! `base::SkipList::insert` returns one on the writer's path.

use std::fs;
use std::path::{Path, PathBuf};

/// APIs that bump a per-node reference count on every node they hand out.
const FORBIDDEN: &[&str] = &[
    "SkipMap",
    "SkipSet",
    "skiplist::map",
    "skiplist::set",
    "ref_iter",
    "ref_range",
    "RefIter",
    "RefRange",
];

/// `s` without `//` line comments and `/* */` block comments. String
/// literals are not parsed; the memtable source has none containing `//`.
fn strip_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    loop {
        let line = rest.find("//");
        let block = rest.find("/*");
        match (line, block) {
            (None, None) => {
                out.push_str(rest);
                return out;
            }
            (Some(l), b) if b.is_none_or(|b| l < b) => {
                out.push_str(&rest[..l]);
                rest = &rest[l..];
                rest = rest.find('\n').map_or("", |n| &rest[n..]);
            }
            (_, Some(b)) => {
                out.push_str(&rest[..b]);
                rest = &rest[b + 2..];
                rest = rest.find("*/").map_or("", |e| &rest[e + 2..]);
            }
            (Some(_), None) => unreachable!(),
        }
    }
}

/// `dir`'s `.rs` files, recursively, skipping test modules.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.map(|e| e.expect("read_dir").path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "tests") {
                sources(&p, out);
            }
        } else if p.extension().is_some_and(|e| e == "rs")
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n != "tests.rs" && !n.ends_with("_tests.rs"))
        {
            out.push(p);
        }
    }
}

#[test]
fn strip_comments_keeps_code_and_drops_comments() {
    let src = "a // SkipMap\n/// doc SkipMap\nb /* SkipMap */ c\n//! x\nd";
    let got = strip_comments(src);
    assert!(!got.contains("SkipMap"), "{got:?}");
    for code in ["a ", "b ", " c", "d"] {
        assert!(got.contains(code), "{got:?} lost {code:?}");
    }
}

#[test]
fn memtable_source_uses_no_reference_counting_skiplist_api() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = vec![src.join("memtable.rs")];
    sources(&src.join("memtable"), &mut files);

    let mut found = Vec::new();
    for f in &files {
        let text = fs::read_to_string(f).unwrap_or_else(|e| panic!("read {}: {e}", f.display()));
        let code = strip_comments(&text);
        for (n, line) in code.lines().enumerate() {
            for bad in FORBIDDEN {
                if line.contains(bad) {
                    found.push(format!(
                        "{}:{}: `{bad}` in `{}`",
                        f.display(),
                        n + 1,
                        line.trim()
                    ));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "the memtable uses reference-counting skiplist APIs (requirement 2 asks for \
         guard-scoped `base::SkipList` reads or an equivalent):\n{}",
        found.join("\n")
    );
}
