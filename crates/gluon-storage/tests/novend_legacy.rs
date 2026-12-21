//! Slice 060 §4.4 (`the design notes`):
//! **old pages parse identically** (ruling R1 (A): `NO_VEND` is page-level
//! only; a key page with `NO_VEND` clear and `vheap_len` 0 stays valid).
//!
//! `tests/golden/gtb2-v0/` holds byte copies of every `tests/golden/gtb2/
//! *.gtb` as it was on `main` at the slice's red commit. They are frozen:
//! never reblessed (§5), so they stay the pre-slice format after the
//! implementer reblesses `gtb2/`. Each file:
//!
//! - opens under its recorded identity, at every SIMD level;
//! - passes the table checks a reader runs (`Table2::open`: footer,
//!   filter, index; a full iteration: every group's K1, full key check and
//!   run pages; a point read of every key);
//! - reads back its golden input exactly (the generators of `g1_golden` /
//!   `g3a_golden`, and `rdel_fmt_golden`'s `E200`);
//! - agrees between `parse_key_page` and `KeyPageView` (every level) on
//!   every key page;
//! - its key pages with `vheap_len` 0 have `NO_VEND` (bit 8) clear, and
//!   at least one such page exists in every `C` = 0 file.
//!
//! Not checked here: `table2::verify_table` itself. It is `pub(crate)` and
//! reached only through `Db::verify` on a store whose manifest names the
//! table; the checks above are what it runs on the key, run and index
//! pages (reported in the red-commit report).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test novend_legacy`.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::path::PathBuf;

use g3a_util::inputs::*;
use g3a_util::*;
use gluon_storage::page::{PageEntry, ValueKind, ValueLoc};

fn v0_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gtb2-v0")
        .join(format!("{name}.gtb"))
}

/// `rdel_fmt_golden`'s `E200`: keys `k0000` to `k0199`, 16-byte values,
/// sequences 1,000 to 1,199.
fn e200() -> Model {
    let mut m = Model::default();
    for i in 0..200u64 {
        let k = format!("k{i:04}");
        let v = format!("value-{i:010}");
        m.put(k.as_bytes(), 1000 + i, Kind::Value, v.as_bytes());
    }
    m
}

/// Every frozen file: `(name, identity, input, (C, O))`.
fn cases() -> Vec<(&'static str, ObjectIdentity, Model, BuilderConfig)> {
    let c0 = cfg(0, 0, 75, 128, 2);
    vec![
        ("g-keyonly", GOLDEN_ID, keyonly_input(), c0),
        ("g-keyonly-forged", GOLDEN_ID, forged_input(&c0), c0),
        (
            "g-inline",
            GOLDEN_ID,
            keyonly_input(),
            cfg(1024, 0, 75, 128, 2),
        ),
        (
            "g-mixed",
            GOLDEN_ID,
            mixed_input(),
            cfg(1024, 0, 75, 128, 2),
        ),
        ("g-cutoff-c0", GOLDEN_ID, mixed_input(), c0),
        (
            "g-cutoff-c2048",
            GOLDEN_ID,
            mixed_input(),
            cfg(2048, 0, 75, 128, 2),
        ),
        (
            "g-close-tie0",
            GOLDEN_ID,
            close_input(),
            cfg(0, 0, 0, 128, 2),
        ),
        ("g-close-tie75", GOLDEN_ID, close_input(), c0),
        ("g-close-s128-r2", GOLDEN_ID, close_input(), c0),
        (
            "g-close-s128-r5",
            GOLDEN_ID,
            close_input(),
            cfg(0, 0, 75, 128, 5),
        ),
        (
            "g-versions-o0",
            GOLDEN_ID,
            versions_input(),
            cfg(512, 0, 75, 128, 2),
        ),
        (
            "g-versions-oc",
            GOLDEN_ID,
            versions_input(),
            cfg(512, 512, 75, 128, 2),
        ),
        ("g-rdel", ID, e200(), c0),
        ("g-rdel-only", ID, Model::default(), c0),
        ("g-rdel-span", ID, e200(), c0),
    ]
}

/// Every `*.gtb` in `gtb2-v0/` is a case (no file is left unchecked).
#[test]
fn every_frozen_file_has_a_case() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/gtb2-v0");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .into_string()
                .expect("utf-8")
        })
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| n.trim_end_matches(".gtb").to_string())
        .collect();
    files.sort();
    let mut names: Vec<String> = cases().iter().map(|c| c.0.to_string()).collect();
    names.sort();
    assert_eq!(files, names, "gtb2-v0/ files and the cases");
}

/// Checks one frozen file; see the module docs.
fn check_frozen(name: &str, id: ObjectIdentity, m: &Model, c: &BuilderConfig) {
    let path = v0_path(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{name}: {}: {e}", path.display()));
    assert_eq!(bytes.len() % PAGE_SIZE, 0, "{name}: whole pages");
    let n = (bytes.len() / PAGE_SIZE) as u32;
    let pages: Vec<PageBuf> = bytes
        .chunks(PAGE_SIZE)
        .map(|ch| ch.try_into().expect("a page"))
        .collect();
    let mut empty_heaps = 0usize;
    for k in levels() {
        let ctx = format!("{name}: level {}", k.level());
        let (fs, p) = fs_with_bytes(&bytes, &id);
        let t = no_panic(|| Table2::open_with_kernels(&fs, &p, n, id, k))
            .unwrap_or_else(|e| panic!("{ctx}: open panicked: {e}"))
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        // Reads back the golden input, entry by entry.
        let back = no_panic(|| scan_all(&t))
            .unwrap_or_else(|e| panic!("{ctx}: scan panicked: {e}"))
            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let es = m.entries();
        assert_eq!(back.len(), es.len(), "{ctx}: entries");
        for (i, (g, e)) in back.iter().zip(&es).enumerate() {
            assert!(
                g.0 == e.key && g.1 == e.seq && g.2 == e.kind && g.3 == e.value,
                "{ctx}: entry {i} does not read back"
            );
        }
        point_reads_against_model(&t, m).unwrap_or_else(|e| panic!("{ctx}: point reads: {e}"));
        // Every key page: both parsers, the same entries; NO_VEND clear.
        let tctx = t.context();
        let key_pages = t.footer().key_pages;
        empty_heaps = 0;
        for ord in 0..key_pages {
            let g = t
                .group(ord)
                .unwrap_or_else(|| panic!("{ctx}: key page {ord}: no level 0 entry"));
            let page = &pages[g.page as usize];
            let h = hdr(page);
            let kp = no_panic(|| parse_key_page(page, g.page, &tctx))
                .unwrap_or_else(|e| panic!("{ctx}: page {}: parse_key_page panicked: {e}", g.page))
                .unwrap_or_else(|e| panic!("{ctx}: page {}: parse_key_page: {e}", g.page));
            let v = no_panic(|| KeyPageView::parse_with_kernels(page, g.page, &tctx, k))
                .unwrap_or_else(|e| panic!("{ctx}: page {}: view panicked: {e}", g.page))
                .unwrap_or_else(|e| panic!("{ctx}: page {}: view: {e}", g.page));
            assert_eq!(v.len(), kp.entries().len(), "{ctx}: page {}: n", g.page);
            for (i, e) in kp.entries().iter().enumerate() {
                assert_eq!(&v.entry(i), e, "{ctx}: page {}: entry {i}", g.page);
            }
            if h.vheap_len == 0 {
                empty_heaps += 1;
                assert_eq!(
                    h.flags & NO_VEND,
                    0,
                    "{ctx}: page {}: a pre-slice page with an empty heap has NO_VEND set",
                    g.page
                );
                assert_ne!(
                    h.vend_off, 0,
                    "{ctx}: page {}: a pre-slice page has its vend column",
                    g.page
                );
            }
        }
    }
    if c.inline_max == 0 && !m.is_empty() {
        assert!(
            empty_heaps > 0,
            "{name}: test bug: no key page with vheap_len 0 (nothing legacy to check)"
        );
    }
}

macro_rules! frozen {
    ($test:ident, $name:literal) => {
        #[test]
        fn $test() {
            let (name, id, m, c) = cases().into_iter().find(|c| c.0 == $name).expect("a case");
            check_frozen(name, id, &m, &c);
        }
    };
}

frozen!(v0_g_keyonly, "g-keyonly");
frozen!(v0_g_keyonly_forged, "g-keyonly-forged");
frozen!(v0_g_inline, "g-inline");
frozen!(v0_g_mixed, "g-mixed");
frozen!(v0_g_cutoff_c0, "g-cutoff-c0");
frozen!(v0_g_cutoff_c2048, "g-cutoff-c2048");
frozen!(v0_g_close_tie0, "g-close-tie0");
frozen!(v0_g_close_tie75, "g-close-tie75");
frozen!(v0_g_close_s128_r2, "g-close-s128-r2");
frozen!(v0_g_close_s128_r5, "g-close-s128-r5");
frozen!(v0_g_versions_o0, "g-versions-o0");
frozen!(v0_g_versions_oc, "g-versions-oc");
frozen!(v0_g_rdel, "g-rdel");
frozen!(v0_g_rdel_only, "g-rdel-only");
frozen!(v0_g_rdel_span, "g-rdel-span");

/// Legacy and lean encodings of the same entries read back the same: the
/// frozen `g-keyonly`'s key pages with an empty heap, re-encoded by the
/// spec oracle with `lean_pages` (`NO_VEND`, no column), parse to the same
/// entries as the frozen page (inline values compared by bytes, not by
/// page-absolute location: [`ByBytes`]). Red until the parsers know bit 8.
#[test]
fn legacy_and_lean_pages_parse_to_the_same_entries() {
    let c0 = cfg(0, 0, 75, 128, 2);
    let m = keyonly_input();
    let legacy = oracle_region(&m, &c0, GOLDEN_ID);
    let bytes = std::fs::read(v0_path("g-keyonly")).expect("g-keyonly");
    // The oracle at lean off is the frozen file's group region.
    for (p, pg) in legacy.pages.iter().enumerate() {
        assert!(
            pg[..] == bytes[p * PAGE_SIZE..(p + 1) * PAGE_SIZE],
            "test bug: the oracle differs from frozen g-keyonly at page {p}"
        );
    }
    let ctx = ctx_of_oracle(&legacy, &c0);
    let mut compared = 0;
    for (k, r) in legacy.partition.iter().enumerate() {
        let es = &legacy.entries[r.clone()];
        let p = legacy.refs[k].page;
        if hdr(&legacy.pages[p as usize]).vheap_len != 0 {
            continue;
        }
        let cont_next = k + 1 < legacy.partition.len() && legacy.entries[r.end].same_key;
        let (lean_page, _) = encode_key_page_lean(
            es,
            cont_next,
            p,
            GOLDEN_ID.object_id,
            seed_of(&GOLDEN_ID),
            true,
        );
        assert_ne!(hdr(&lean_page).flags & NO_VEND, 0, "test bug: not lean");
        let old = parse_key_page(&legacy.pages[p as usize], p, &ctx)
            .unwrap_or_else(|e| panic!("legacy page {p}: {e}"));
        for k in levels() {
            let ctx_l = format!("lean page {p}, level {}", k.level());
            let new = no_panic(|| parse_key_page(&lean_page, p, &ctx))
                .unwrap_or_else(|e| panic!("{ctx_l}: parse_key_page panicked: {e}"))
                .unwrap_or_else(|e| panic!("{ctx_l}: parse_key_page: {e}"));
            let old_pg = &legacy.pages[p as usize][..];
            assert_eq!(
                all_by_bytes(new.entries(), &lean_page, &ctx_l),
                all_by_bytes(old.entries(), old_pg, &ctx_l),
                "{ctx_l}: entries"
            );
            let v = no_panic(|| KeyPageView::parse_with_kernels(&lean_page, p, &ctx, k))
                .unwrap_or_else(|e| panic!("{ctx_l}: view panicked: {e}"))
                .unwrap_or_else(|e| panic!("{ctx_l}: view: {e}"));
            assert_eq!(v.len(), old.entries().len(), "{ctx_l}: view n");
            for (i, e) in old.entries().iter().enumerate() {
                assert_eq!(
                    by_bytes(&v.entry(i), &lean_page, &ctx_l),
                    by_bytes(e, old_pg, &ctx_l),
                    "{ctx_l}: entry {i}"
                );
            }
        }
        compared += 1;
    }
    assert!(compared > 0, "test bug: no page with an empty heap");
}

/// An entry with its inline value as bytes (`page[start..end]`) instead of
/// its location. `ValueLoc::Inline` is page-absolute and `NO_VEND` moves
/// the value heap (`vheap_off`), so an empty inline value has a different
/// location in a legacy page and in a `NO_VEND` page of the same entries
/// (slice 060 ruling B). The engine's location semantics stay as they are
/// (`g42_hostile`, `g42_differential`); two layouts compare by bytes.
#[derive(Debug, PartialEq, Eq)]
struct ByBytes {
    key: Vec<u8>,
    seq: u64,
    kind: ValueKind,
    same_key: bool,
    /// `Some(bytes)` for an inline value; `None` otherwise.
    inline: Option<Vec<u8>>,
    /// The location of a non-inline value; `ValueLoc::None` for inline.
    loc: ValueLoc,
}

fn by_bytes(e: &PageEntry, page: &[u8], what: &str) -> ByBytes {
    let (inline, loc) = match e.value {
        ValueLoc::Inline { start, end } => (
            Some(
                page.get(start..end)
                    .unwrap_or_else(|| panic!("{what}: inline {start}..{end} past the page"))
                    .to_vec(),
            ),
            ValueLoc::None,
        ),
        other => (None, other),
    };
    ByBytes {
        key: e.key.clone(),
        seq: e.seq,
        kind: e.kind,
        same_key: e.same_key,
        inline,
        loc,
    }
}

fn all_by_bytes(es: &[PageEntry], page: &[u8], what: &str) -> Vec<ByBytes> {
    es.iter().map(|e| by_bytes(e, page, what)).collect()
}

/// The parser's table context for an oracle region under `c` at the
/// golden identity.
fn ctx_of_oracle(r: &OracleRegion, c: &BuilderConfig) -> TableContext {
    TableContext {
        object_id: GOLDEN_ID.object_id,
        seed: seed_of(&GOLDEN_ID),
        cutoffs: cut(c.inline_max, c.old_inline_max),
        group_pages: r.group_pages,
        large_pages: r.large_pages,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}
