//! Slice 049a §4.6 (`the design notes`):
//! golden tables with a range-tombstone section.
//!
//! The identity is `g1_util::ID` and the writer numbers are `(C, O, tie,
//! S, R) = (0, 0, 75, 128, 2)`; 10 bits per key. `E200` is keys `k0000` to
//! `k0199`, 16-byte values, sequences 1,000 to 1,199.
//!
//! | File | Content |
//! |---|---|
//! | `gtb2/g-rdel.gtb` | `E200`; `[a, c) {900, 500, 100}`, `[k0050, k0060) {2100}`, `[k0060, k0070) {2200, 2100}`, `[k0150, inf) {2300}` |
//! | `gtb2/g-rdel-only.gtb` | no entries; `["", m) {7}`, `[x, z) {9, 3}` |
//! | `gtb2/g-rdel-span.gtb` | `E200`; five fragments of 1,000-byte bounds, one sequence each: a stream of 10,065 bytes over three pages, no record ending at 4,064 or 8,128 |
//!
//! For each: every SIMD level builds the same bytes, equal to the
//! reference encoder (`rdel_fmt_util::section`); the table reads back (the
//! list and every entry); the bytes equal the checked-in file. A reader
//! test opens each checked-in file, so a file written on one architecture
//! is read on the other.
//!
//! **Blessing.** The files do not exist at the red commit; the maintainer
//! writes them once the slice is green:
//!
//! ```sh
//! GLUON_BLESS=1 scripts/heavy cargo test -p gluon-storage --release --test rdel_fmt_golden
//! ```
//!
//! Every existing golden (`gb2/`, `gtb2/`, `g3b_format`'s and `wal_v2`'s
//! constants) must stay byte-identical; their tests are unedited.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

use std::path::PathBuf;

use g3a_util::*;
use rdel_fmt_util::section::{RdTable, build_rd, rd_table, record_ends, stream};
use rdel_fmt_util::{Frag, e200, fr, frags_of};

fn o() -> Table2Options {
    topts(cfg(0, 0, 75, 128, 2))
}

fn gtb2_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gtb2")
        .join(format!("{name}.gtb"))
}

fn bless() -> bool {
    std::env::var("GLUON_BLESS").ok().as_deref() == Some("1")
}

fn g_rdel() -> Vec<Frag> {
    vec![
        fr(b"a", Some(b"c"), &[900, 500, 100]),
        fr(b"k0050", Some(b"k0060"), &[2100]),
        fr(b"k0060", Some(b"k0070"), &[2200, 2100]),
        fr(b"k0150", None, &[2300]),
    ]
}

fn g_rdel_only() -> Vec<Frag> {
    vec![fr(b"", Some(b"m"), &[7]), fr(b"x", Some(b"z"), &[9, 3])]
}

/// Five fragments `["s{i}" + 998 × a, "s{i}" + 998 × b)`, sequence 3,000 + i.
fn g_rdel_span() -> Vec<Frag> {
    (0..5u64)
        .map(|i| {
            let mut s = format!("s{i}").into_bytes();
            let mut e = s.clone();
            s.resize(1000, b'a');
            e.resize(1000, b'b');
            fr(&s, Some(&e), &[3000 + i])
        })
        .collect()
}

/// The golden cases: `(file, entries, fragments)`.
fn cases() -> Vec<(&'static str, Model, Vec<Frag>)> {
    vec![
        ("g-rdel", e200(), g_rdel()),
        ("g-rdel-only", Model::default(), g_rdel_only()),
        ("g-rdel-span", e200(), g_rdel_span()),
    ]
}

/// The table reads back: its list, fragment by fragment, and every entry.
fn reads_back(pages: &[PageBuf], m: &Model, frags: &[Frag], name: &str) {
    let t = open_ok(pages, ID, scalar(), name);
    let got = t.range_dels().unwrap_or_else(|| panic!("{name}: no list"));
    rdel_util::assert_frags_eq(name, &frags_of(got), frags);
    let back = scan_all(&t).unwrap_or_else(|e| panic!("{name}: scan: {e}"));
    let es = m.entries();
    assert_eq!(back.len(), es.len(), "{name}: entries");
    for (i, (g, e)) in back.iter().zip(&es).enumerate() {
        assert!(
            g.0 == e.key && g.1 == e.seq && g.2 == e.kind && g.3 == e.value,
            "{name}: entry {i} does not read back"
        );
    }
    point_reads_against_model(&t, m).unwrap_or_else(|e| panic!("{name}: point reads: {e}"));
}

fn golden(name: &str, m: &Model, frags: &[Frag]) {
    let want: RdTable = rd_table(m, &o(), ID, frags);
    let mut built: Option<Vec<PageBuf>> = None;
    for k in levels() {
        let ctx = format!("{name}: level {}", k.level());
        let (pages, meta) = build_rd(m, frags, &o(), ID, k, &ctx);
        assert_eq!(pages.len(), want.pages.len(), "{ctx}: page count");
        for (p, (a, b)) in pages.iter().zip(&want.pages).enumerate() {
            if let Some(at) = a.iter().zip(b.iter()).position(|(x, y)| x != y) {
                panic!("{ctx}: page {p} differs from the reference at byte {at:#05x}");
            }
        }
        assert_eq!(meta.footer, want.footer, "{ctx}: footer");
        if let Some(b) = &built {
            assert!(b == &pages, "{ctx}: bytes differ from the scalar level");
        }
        built = Some(pages);
    }
    let pages = built.expect("at least the scalar level");
    reads_back(&pages, m, frags, name);

    let path = gtb2_path(name);
    let bytes = pages.as_flattened();
    if bless() {
        std::fs::create_dir_all(path.parent().unwrap()).expect("golden dir");
        std::fs::write(&path, bytes).unwrap_or_else(|e| panic!("{name}: bless: {e}"));
        return;
    }
    let have = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "{name}: golden table {} is missing ({e}). The maintainer blesses it once the \
             slice is green: GLUON_BLESS=1 cargo test --test rdel_fmt_golden",
            path.display()
        )
    });
    assert_eq!(have.len(), bytes.len(), "{name}: golden table length");
    if let Some(at) = have.iter().zip(bytes).position(|(a, b)| a != b) {
        panic!(
            "{name}: bytes differ from the golden table {} in page {} at byte {:#05x}",
            path.display(),
            at / PAGE_SIZE,
            at % PAGE_SIZE
        );
    }
}

#[test]
fn g_rdel_golden() {
    let (n, m, f) = cases().swap_remove(0);
    golden(n, &m, &f);
}

#[test]
fn g_rdel_only_golden() {
    let (n, m, f) = cases().swap_remove(1);
    let t = rd_table(&m, &o(), ID, &f);
    assert_eq!(
        t.n_pages(),
        2,
        "g-rdel-only: one section page and the footer"
    );
    golden(n, &m, &f);
}

#[test]
fn g_rdel_span_golden() {
    let (n, m, f) = cases().swap_remove(2);
    let ends = record_ends(&f);
    assert_eq!(stream(&f).len(), 10_065, "g-rdel-span: the stream");
    assert!(ends.iter().all(|&e| e % 2013 == 0), "2,013 bytes a record");
    assert!(
        !ends.contains(&4064) && !ends.contains(&8128),
        "no record ends at a page boundary"
    );
    let t = rd_table(&m, &o(), ID, &f);
    assert_eq!(t.rd.len(), 3, "g-rdel-span: three section pages");
    golden(n, &m, &f);
}

/// Each checked-in file opens and reads back as its input (the reader
/// side, so a file written on one architecture is read on the other).
#[test]
fn golden_files_read_back() {
    if bless() {
        return;
    }
    for (name, m, f) in cases() {
        let path = gtb2_path(name);
        let have = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "{name}: golden table {} is missing ({e}). The maintainer blesses it once \
                 the slice is green",
                path.display()
            )
        });
        assert_eq!(have.len() % PAGE_SIZE, 0, "{name}: whole pages");
        let pages: Vec<PageBuf> = have
            .chunks(PAGE_SIZE)
            .map(|c| c.try_into().unwrap())
            .collect();
        for k in levels() {
            let t = open_ok(&pages, ID, k, name);
            assert!(
                t.range_dels().is_some(),
                "{name}: level {}: the list",
                k.level()
            );
        }
        reads_back(&pages, &m, &f, name);
    }
}
