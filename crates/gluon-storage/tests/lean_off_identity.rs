//! Slice 060 §0 item 5 (`the design notes`):
//! with `lean_pages` false, every table is byte-identical to `main`'s.
//!
//! - **Builder level.** Each golden input of `g1_golden` and `g3a_golden`
//!   that exists on `main`, built with `lean_pages: false`, equals `main`'s
//!   frozen bytes: G1's page hashes in `tests/golden/gb2/<case>.txt` as
//!   they are on `main`, the whole tables in `tests/golden/gtb2-v0/` (byte
//!   copies taken at the red commit) and the per-page hash lists
//!   `tests/golden/gtb2/g-cap.txt` and `g-large.txt`. No page has
//!   `NO_VEND`. (The new `g-seq0` cases have no bytes on `main`, so they
//!   are not here: review note of the red-commit brief.)
//! - **Engine level** (`seq0_util/identity.rs`). A fixed script on
//!   `SimFs` leaves every bottom entry with its original seq, no key page
//!   with `NO_VEND`, and every table file byte-identical to what the same
//!   script writes on `main` (XXH3-64 digests recorded at `83986c6`).
//! - The same script with `lean_pages: true` differs from those digests (a
//!   guard that the test can fail). Red until the slice is implemented.
//!
//! The `Seq0IgnoresOption` canary (zeroing with the option off) must fail
//! the engine-level case (`seq0_canary.rs`).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test lean_off_identity`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod seq0_util;

use std::path::PathBuf;

use g2_util::build_at;
use g3a_util::inputs::*;
use g3a_util::*;
use seq0_util::identity;

fn off(c: BuilderConfig) -> BuilderConfig {
    BuilderConfig {
        lean_pages: false,
        ..c
    }
}

/// The page hash lines (`NNNNN [section] HASH`) of a checked-in golden
/// text file: `(logical page, hash)`.
fn hash_lines(path: &PathBuf) -> Vec<(u32, u64)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| l.as_bytes().first().is_some_and(u8::is_ascii_digit))
        .map(|l| {
            let mut w = l.split_whitespace();
            let p = w.next().expect("page").parse().expect("page number");
            let h = w.last().expect("hash");
            (p, u64::from_str_radix(h, 16).expect("hash"))
        })
        .collect()
}

fn golden(dir: &str, file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(dir)
        .join(file)
}

/// No key page of `pages` (key pages at `keys`) has `NO_VEND`.
fn no_no_vend(pages: &[PageBuf], keys: &[u32], ctx: &str) {
    for &p in keys {
        assert_eq!(
            hdr(&pages[p as usize]).flags & NO_VEND,
            0,
            "{ctx}: key page {p} has NO_VEND with lean_pages false"
        );
    }
}

/// G1's cases: `(file, input, writer numbers)`.
fn g1_cases() -> Vec<(&'static str, Model, BuilderConfig)> {
    let c0 = cfg(0, 0, 75, 128, 2);
    vec![
        ("g-keyonly", keyonly_input(), c0),
        ("g-inline", keyonly_input(), cfg(1024, 0, 75, 128, 2)),
        ("g-mixed", mixed_input(), cfg(1024, 0, 75, 128, 2)),
        ("g-cutoff-c0", mixed_input(), c0),
        ("g-cutoff-c2048", mixed_input(), cfg(2048, 0, 75, 128, 2)),
        ("g-close-tie0", close_input(), cfg(0, 0, 0, 128, 2)),
        ("g-close-tie75", close_input(), c0),
        ("g-close-s128-r2", close_input(), c0),
        ("g-close-s128-r5", close_input(), cfg(0, 0, 75, 128, 5)),
        ("g-versions-o0", versions_input(), cfg(512, 0, 75, 128, 2)),
        ("g-versions-oc", versions_input(), cfg(512, 512, 75, 128, 2)),
        ("g-cap", cap_input(), c0),
        ("g-default", mixed_input(), BuilderConfig::default()),
        ("g-large", large_input(), c0),
    ]
}

/// Builder level, pages: every G1 golden input at `lean_pages` false gives
/// G1's checked-in page hashes, at every level.
#[test]
fn builder_pages_equal_main_with_lean_off() {
    assert!(
        !BuilderConfig::default().lean_pages,
        "lean_pages defaults to false"
    );
    for (name, m, c) in g1_cases() {
        let c = off(c);
        let want = hash_lines(&golden("gb2", &format!("{name}.txt")));
        for k in levels() {
            let ctx = format!("{name}: level {}", k.level());
            let r = build_at(&m, &c, GOLDEN_ID, k, &ctx);
            assert_eq!(r.pages.len(), want.len(), "{ctx}: page count");
            for (p, h) in &want {
                assert_eq!(
                    xxh3(&r.pages[*p as usize], 0),
                    *h,
                    "{ctx}: logical page {p} differs from main's gb2/{name}.txt"
                );
            }
            no_no_vend(&r.pages, &key_page_numbers(&r.pages, r.group_pages), &ctx);
            if name == "g-large" {
                break; // 8,000 pages: the scalar level is enough.
            }
        }
    }
}

/// G3a's whole-table cases.
fn g3a_cases() -> Vec<(&'static str, Model, BuilderConfig)> {
    let c0 = cfg(0, 0, 75, 128, 2);
    vec![
        ("g-keyonly", keyonly_input(), c0),
        ("g-keyonly-forged", forged_input(&c0), c0),
        ("g-inline", keyonly_input(), cfg(1024, 0, 75, 128, 2)),
        ("g-mixed", mixed_input(), cfg(1024, 0, 75, 128, 2)),
        ("g-cutoff-c0", mixed_input(), c0),
        ("g-cutoff-c2048", mixed_input(), cfg(2048, 0, 75, 128, 2)),
        ("g-close-tie0", close_input(), cfg(0, 0, 0, 128, 2)),
        ("g-close-tie75", close_input(), c0),
        ("g-close-s128-r2", close_input(), c0),
        ("g-close-s128-r5", close_input(), cfg(0, 0, 75, 128, 5)),
        ("g-versions-o0", versions_input(), cfg(512, 0, 75, 128, 2)),
        ("g-versions-oc", versions_input(), cfg(512, 512, 75, 128, 2)),
    ]
}

/// Builder level, tables: every G3a whole-table input at `lean_pages`
/// false equals its frozen copy in `gtb2-v0/`, at every level; G-cap and
/// G-large equal their checked-in page hash lists.
#[test]
fn builder_tables_equal_main_with_lean_off() {
    for (name, m, c) in g3a_cases() {
        let o = topts(off(c));
        let want = std::fs::read(golden("gtb2-v0", &format!("{name}.gtb")))
            .unwrap_or_else(|e| panic!("{name}: gtb2-v0: {e}"));
        for k in levels() {
            let ctx = format!("{name}: level {}", k.level());
            let (pages, meta) = build_pages(&m, &o, GOLDEN_ID, k, &ctx);
            let bytes = pages.as_flattened();
            assert_eq!(bytes.len(), want.len(), "{ctx}: table length");
            if let Some(at) = bytes.iter().zip(&want).position(|(a, b)| a != b) {
                panic!(
                    "{ctx}: differs from main's gtb2-v0/{name}.gtb at page {} byte {:#05x}",
                    at / PAGE_SIZE,
                    at % PAGE_SIZE
                );
            }
            let t = open_ok(&pages, GOLDEN_ID, scalar(), &ctx);
            let keys: Vec<u32> = (0..meta.footer.key_pages)
                .map(|o| t.group(o).expect("key page").page)
                .collect();
            no_no_vend(&pages, &keys, &ctx);
        }
    }
    for (name, m) in [("g-cap", cap_input()), ("g-large", large_input())] {
        let o = topts(off(cfg(0, 0, 75, 128, 2)));
        let want = hash_lines(&golden("gtb2", &format!("{name}.txt")));
        let (pages, _) = build_pages(&m, &o, GOLDEN_ID, scalar(), name);
        assert_eq!(pages.len(), want.len(), "{name}: page count");
        for (p, h) in &want {
            assert_eq!(
                xxh3(&pages[*p as usize], 0),
                *h,
                "{name}: logical page {p} differs from main's gtb2/{name}.txt"
            );
        }
    }
}

/// Engine level, `lean_pages` false: the script's tables equal `main`'s.
#[test]
fn engine_tables_equal_main_with_lean_off() {
    identity::engine_identity_with_lean_off();
}

/// Engine level, `lean_pages` true: the same script writes other bytes.
#[test]
fn engine_tables_differ_with_lean_on() {
    identity::engine_lean_on_differs();
}
