//! Slice 038 (G3a), acceptance 4: golden tables (design 04 §1.9 "Golden
//! files", as whole table v2 objects).
//!
//! The inputs are G1's (`g3a_util::inputs`, pinned to the input hashes in
//! G1's golden files), with G1's golden identity and the writer numbers of
//! §1.9. For every case:
//!
//! 1. every SIMD level builds the same bytes, equal to the reference writer;
//! 2. the group and large regions equal G1's checked-in golden page hashes
//!    (`tests/golden/gb2/<case>.txt`), so the table wraps exactly the pages
//!    slice 034 pinned;
//! 3. the table reads back as the input;
//! 4. the bytes equal the checked-in golden file:
//!    `tests/golden/gtb2/<case>.gtb`, the whole object, for every case
//!    §1.9 stores "as the whole table"; `tests/golden/gtb2/<case>.txt`, a
//!    per-page XXH3-64 list (seed 0) with the section of each page, for
//!    G-cap and G-large.
//!
//! A reader test opens each checked-in `.gtb` and compares every entry with
//! the input, so a file written on one architecture is read on the other.
//!
//! **Blessing.** The files do not exist at the red commit; the maintainer
//! writes them in one commit once the slice is green:
//!
//! ```sh
//! GLUON_BLESS=1 scripts/heavy cargo test -p gluon-storage --release --test g3a_golden
//! ```
//!
//! | File | Input | `(C, O, tie, S, R)` |
//! |---|---|---|
//! | `g-keyonly` | G-keyonly: 1,000 entries, values 0–100 B, tombstones, long keys (two index levels or more) | (0, 0, 75, 128, 2) |
//! | `g-keyonly-forged` | G-keyonly plus a value holding a sealed key page image for its own logical page | (0, 0, 75, 128, 2) |
//! | `g-inline` | G-keyonly | (1,024, 0, 75, 128, 2) |
//! | `g-mixed` | G-mixed | (1,024, 0, 75, 128, 2) |
//! | `g-cutoff-c0`, `g-cutoff-c2048` | G-mixed | (0, 0, ...), (2,048, 0, ...) |
//! | `g-close-tie0`, `-tie75`, `-s128-r2`, `-s128-r5` | G-close | (0, 0, 0, 128, 2), (0, 0, 75, 128, 2), (0, 0, 75, 128, 2), (0, 0, 75, 128, 5) |
//! | `g-versions-o0`, `g-versions-oc` | G-versions | (512, 0, ...), (512, 512, ...) |
//! | `g-cap` (hash list) | G-cap | (0, 0, 75, 128, 2) |
//! | `g-large` (hash list) | G-large | (0, 0, 75, 128, 2) |
//!
//! Every table uses 10 bits per key for its filter.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::fmt::Write as _;
use std::path::PathBuf;

use g3a_util::inputs::*;
use g3a_util::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stored {
    WholeTable,
    HashList,
}

fn gtb2_path(name: &str, ext: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gtb2")
        .join(format!("{name}.{ext}"))
}

fn bless() -> bool {
    std::env::var("GLUON_BLESS").ok().as_deref() == Some("1")
}

fn hash_list(name: &str, m: &Model, c: &BuilderConfig, t: &RefTable, pages: &[PageBuf]) -> String {
    let mut s = String::new();
    let id = GOLDEN_ID;
    writeln!(
        s,
        "# gluon table v2 golden file, per-page hashes (slice 038). GLUON_BLESS=1"
    )
    .unwrap();
    writeln!(
        s,
        "# rewrites it; only an maintainer commit that names the format change may"
    )
    .unwrap();
    writeln!(s, "# change it.").unwrap();
    writeln!(s, "case {name}").unwrap();
    writeln!(
        s,
        "writer C={} O={} tie_min_fill={} S={} R={} filter_millibits=10000",
        c.inline_max, c.old_inline_max, c.tie_min_fill, c.small_value_max, c.run_cap_pages
    )
    .unwrap();
    let uuid: String = id.store_uuid.iter().map(|b| format!("{b:02x}")).collect();
    writeln!(
        s,
        "object store_uuid={uuid} origin_shard={} object_id={:#018x} nonce={:#018x}",
        id.origin_shard, id.object_id, id.nonce
    )
    .unwrap();
    writeln!(s, "input entries={} xxh3={:016x}", m.len(), input_hash(m)).unwrap();
    let f = &t.footer;
    writeln!(
        s,
        "pages total={} key={} group={} large={} filter={}x{} index={} levels={}",
        pages.len(),
        f.key_pages,
        f.group_pages,
        f.large_pages,
        f.filter_planes,
        f.filter_pages_per_plane,
        f.index_pages,
        f.index_levels
    )
    .unwrap();
    for (p, page) in pages.iter().enumerate() {
        let sec = section_of(t, p as u32);
        let sec = sec.split(' ').next().unwrap_or("?");
        writeln!(s, "{p:05} {sec} {:016x}", xxh3(page, 0)).unwrap();
    }
    s
}

/// The bytes of `want` equal G1's golden page hashes for the group and
/// large regions.
fn regions_equal_g1(name: &str, g1: &str, pages: &[PageBuf], f: &Footer) {
    let hs = g1_page_hashes(g1);
    let regions = (f.group_pages + f.large_pages) as usize;
    assert_eq!(
        hs.len(),
        regions,
        "{name}: G1's {g1} has {} pages",
        hs.len()
    );
    for (p, h) in hs {
        assert_eq!(
            xxh3(&pages[p as usize], 0),
            h,
            "{name}: logical page {p} differs from G1's golden {g1}"
        );
    }
}

fn golden(name: &str, g1: Option<&str>, m: &Model, c: BuilderConfig, stored: Stored) {
    let o = topts(c);
    let want = ref_table(m, &o, GOLDEN_ID, 1);
    let mut built: Option<Vec<PageBuf>> = None;
    for k in levels() {
        let ctx = format!("{name}: level {}", k.level());
        let (pages, meta) = build_pages(m, &o, GOLDEN_ID, k, &ctx);
        assert_table_eq(&pages, &want, &ctx);
        assert_eq!(meta.footer, want.footer, "{ctx}: footer");
        if let Some(b) = &built {
            assert!(b == &pages, "{ctx}: bytes differ from the scalar level");
        }
        built = Some(pages);
    }
    let pages = built.expect("at least the scalar level");
    if let Some(g1) = g1 {
        regions_equal_g1(name, g1, &pages, &want.footer);
    }
    let t = open_ok(&pages, GOLDEN_ID, scalar(), name);
    let back = scan_all(&t).unwrap_or_else(|e| panic!("{name}: scan: {e}"));
    let es = m.entries();
    assert_eq!(back.len(), es.len(), "{name}: entries");
    for (i, (g, e)) in back.iter().zip(&es).enumerate() {
        assert!(
            g.0 == e.key && g.1 == e.seq && g.2 == e.kind && g.3 == e.value,
            "{name}: entry {i} does not read back"
        );
    }

    match stored {
        Stored::WholeTable => {
            let path = gtb2_path(name, "gtb");
            let bytes = pages.as_flattened();
            if bless() {
                std::fs::create_dir_all(path.parent().unwrap()).expect("golden dir");
                std::fs::write(&path, bytes).unwrap_or_else(|e| panic!("{name}: bless: {e}"));
                return;
            }
            let have = std::fs::read(&path).unwrap_or_else(|e| {
                panic!(
                    "{name}: golden table {} is missing ({e}). The maintainer blesses it \
                     once the slice is green: GLUON_BLESS=1 cargo test --test g3a_golden",
                    path.display()
                )
            });
            assert_eq!(have.len(), bytes.len(), "{name}: golden table length");
            if let Some(at) = have.iter().zip(bytes).position(|(a, b)| a != b) {
                panic!(
                    "{name}: bytes differ from the golden table {} in {} at byte {:#05x}",
                    path.display(),
                    section_of(&want, (at / PAGE_SIZE) as u32),
                    at % PAGE_SIZE
                );
            }
        }
        Stored::HashList => {
            let text = hash_list(name, m, &c, &want, &pages);
            let path = gtb2_path(name, "txt");
            if bless() {
                std::fs::create_dir_all(path.parent().unwrap()).expect("golden dir");
                std::fs::write(&path, &text).unwrap_or_else(|e| panic!("{name}: bless: {e}"));
                return;
            }
            let have = std::fs::read_to_string(&path).unwrap_or_else(|e| {
                panic!(
                    "{name}: golden file {} is missing ({e}). The maintainer blesses it \
                     once the slice is green: GLUON_BLESS=1 cargo test --test g3a_golden",
                    path.display()
                )
            });
            if have != text {
                let first = have
                    .lines()
                    .zip(text.lines())
                    .position(|(a, b)| a != b)
                    .unwrap_or(have.lines().count().min(text.lines().count()));
                panic!(
                    "{name}: differs from the golden file {} at line {}:\n  file:  {:?}\n  built: {:?}",
                    path.display(),
                    first + 1,
                    have.lines().nth(first),
                    text.lines().nth(first)
                );
            }
        }
    }
}

/// The whole-table cases: `(file, G1 file, input, writer numbers)`.
fn whole_table_cases() -> Vec<(&'static str, Option<&'static str>, Model, BuilderConfig)> {
    let c0 = cfg(0, 0, 75, 128, 2);
    vec![
        ("g-keyonly", Some("g-keyonly"), keyonly_input(), c0),
        ("g-keyonly-forged", None, forged_input(&c0), c0),
        (
            "g-inline",
            Some("g-inline"),
            keyonly_input(),
            cfg(1024, 0, 75, 128, 2),
        ),
        (
            "g-mixed",
            Some("g-mixed"),
            mixed_input(),
            cfg(1024, 0, 75, 128, 2),
        ),
        ("g-cutoff-c0", Some("g-cutoff-c0"), mixed_input(), c0),
        (
            "g-cutoff-c2048",
            Some("g-cutoff-c2048"),
            mixed_input(),
            cfg(2048, 0, 75, 128, 2),
        ),
        (
            "g-close-tie0",
            Some("g-close-tie0"),
            close_input(),
            cfg(0, 0, 0, 128, 2),
        ),
        ("g-close-tie75", Some("g-close-tie75"), close_input(), c0),
        (
            "g-close-s128-r2",
            Some("g-close-s128-r2"),
            close_input(),
            c0,
        ),
        (
            "g-close-s128-r5",
            Some("g-close-s128-r5"),
            close_input(),
            cfg(0, 0, 75, 128, 5),
        ),
        (
            "g-versions-o0",
            Some("g-versions-o0"),
            versions_input(),
            cfg(512, 0, 75, 128, 2),
        ),
        (
            "g-versions-oc",
            Some("g-versions-oc"),
            versions_input(),
            cfg(512, 512, 75, 128, 2),
        ),
    ]
}

#[test]
fn golden_inputs_are_g1s() {
    for (name, m) in [
        ("g-keyonly", keyonly_input()),
        ("g-mixed", mixed_input()),
        ("g-close-tie0", close_input()),
        ("g-versions-o0", versions_input()),
        ("g-cap", cap_input()),
        ("g-large", large_input()),
    ] {
        let want = format!("input entries={} xxh3={:016x}", m.len(), input_hash(&m));
        assert_eq!(
            g1_input_line(name),
            want,
            "{name}: the copied input drifted from G1's"
        );
    }
}

#[test]
fn golden_inputs_exercise_their_cases() {
    // From the reference writer alone (test-bug guards).
    let c0 = cfg(0, 0, 75, 128, 2);
    let ko = ref_table(&keyonly_input(), &topts(c0), GOLDEN_ID, 1);
    assert!(
        ko.levels.len() >= 2,
        "g-keyonly: {} index levels",
        ko.levels.len()
    );
    let fo = ref_table(&forged_input(&c0), &topts(c0), GOLDEN_ID, 1);
    let (p, j, _) = forged_place(&forged_input(&c0), &c0);
    let forged = fo.pages[(p + 1 + j) as usize];
    assert_eq!(
        le32(&forged, 0xFF0),
        p + 1 + j,
        "forged: stamped for its own page"
    );
    assert_eq!(forged[0xFF4], PAGE_TYPE_DATA, "forged: a key page image");
    assert_eq!(
        le64(&forged, 0xFF8),
        xxh3(&forged[..0xFF8], seed_of(&GOLDEN_ID)),
        "forged: correctly checksummed"
    );
    assert!(
        !fo.region.refs.iter().any(|r| r.page == p + 1 + j),
        "forged: the image sits in a run, not at a key page"
    );
}

#[test]
fn golden_g_keyonly() {
    let cs = whole_table_cases();
    for (name, g1, m, c) in cs.into_iter().filter(|c| c.0 == "g-keyonly") {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_keyonly_forged() {
    let c0 = cfg(0, 0, 75, 128, 2);
    let m = forged_input(&c0);
    golden("g-keyonly-forged", None, &m, c0, Stored::WholeTable);

    // Read back, the forged image is a value like any other; the table's
    // key pages are the oracle's, and the image's page is not one of them.
    let o = topts(c0);
    let (pages, meta) = build_pages(&m, &o, GOLDEN_ID, scalar(), "forged");
    let (p, j, _) = forged_place(&m, &c0);
    let t = open_ok(&pages, GOLDEN_ID, scalar(), "forged");
    let mut cache = PageCache::new();
    let got = get_owned(&t, FORGED_KEY, MAX_SEQ, &mut cache).unwrap();
    assert_eq!(
        got,
        m.get(FORGED_KEY, MAX_SEQ),
        "forged: the value reads back"
    );
    for ord in 0..meta.footer.key_pages {
        assert_ne!(
            t.group(ord).unwrap().page,
            p + 1 + j,
            "forged: a key page at the image"
        );
    }

    // Requested as a key page: index level 0 shifts run bytes between the
    // image's group (`run` = j) and the next (the rest), so the next child
    // is named at the image's page. The image verifies (checksum, page_no,
    // page_type) but is not that child: Corruption, never the image's
    // entries.
    let mut rt = ref_table(&m, &o, GOLDEN_ID, 1);
    let k = rt
        .region
        .refs
        .iter()
        .position(|r| r.page == p)
        .expect("the image's group");
    if k + 1 < rt.region.refs.len() {
        let (pj, e) = level0_slot(&rt, k);
        let (pj2, e2) = level0_slot(&rt, k + 1);
        let shift = rt.levels[0][pj].entries[e].value[0] - j as u8;
        rt.levels[0][pj].entries[e].value[0] = j as u8;
        let r2 = &mut rt.levels[0][pj2].entries[e2].value[0];
        *r2 = r2.saturating_add(shift);
        rt.reencode_index_and_footer();
        let tb = open_ok(&rt.pages, GOLDEN_ID, scalar(), "forged, named");
        let next = rt.region.entries[rt.region.partition[k + 1].start]
            .key
            .clone();
        let mut cache = PageCache::new();
        let r = no_panic(|| get_owned(&tb, &next, MAX_SEQ, &mut cache)).unwrap();
        assert!(
            is_corruption(&r),
            "forged image requested as a key page: {r:?}"
        );
    } else {
        panic!("test bug: the forged value's group is the last one");
    }
}

#[test]
fn golden_g_inline() {
    for (name, g1, m, c) in whole_table_cases()
        .into_iter()
        .filter(|c| c.0 == "g-inline")
    {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_mixed() {
    for (name, g1, m, c) in whole_table_cases().into_iter().filter(|c| c.0 == "g-mixed") {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_cutoff() {
    for (name, g1, m, c) in whole_table_cases()
        .into_iter()
        .filter(|c| c.0.starts_with("g-cutoff"))
    {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_close() {
    for (name, g1, m, c) in whole_table_cases()
        .into_iter()
        .filter(|c| c.0.starts_with("g-close"))
    {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_versions() {
    for (name, g1, m, c) in whole_table_cases()
        .into_iter()
        .filter(|c| c.0.starts_with("g-versions"))
    {
        golden(name, g1, &m, c, Stored::WholeTable);
    }
}

#[test]
fn golden_g_cap() {
    golden(
        "g-cap",
        Some("g-cap"),
        &cap_input(),
        cfg(0, 0, 75, 128, 2),
        Stored::HashList,
    );
}

#[test]
fn golden_g_large() {
    golden(
        "g-large",
        Some("g-large"),
        &large_input(),
        cfg(0, 0, 75, 128, 2),
        Stored::HashList,
    );
}

/// Opens every checked-in whole table (not the bytes this build makes) and
/// compares every entry, and a `get` of every key, with the input.
#[test]
fn golden_tables_read_back_from_the_checked_in_files() {
    if bless() {
        return;
    }
    for (name, _, m, c) in whole_table_cases() {
        let path = gtb2_path(name, "gtb");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "{name}: golden table {} is missing ({e}); the maintainer blesses it",
                path.display()
            )
        });
        assert_eq!(bytes.len() % PAGE_SIZE, 0, "{name}: whole pages");
        let n = (bytes.len() / PAGE_SIZE) as u32;
        for k in levels() {
            let (fs, p) = fs_with_bytes(&bytes, &GOLDEN_ID);
            let t = Table2::open_with_kernels(&fs, &p, n, GOLDEN_ID, k)
                .unwrap_or_else(|e| panic!("{name}: level {}: open: {e}", k.level()));
            check_table(
                &t,
                &m,
                &c,
                &format!("{name}: level {}", k.level()),
                &mut SimRng::new(9),
            );
        }
    }
}

// ───────────────────────────── slice 060 ─────────────────────────────

/// Slice 060 §4.4/§5: the lean whole-table cases, `C` = 0 with
/// `lean_pages`: `(file, G1 file, input)`. Their files do not exist at the
/// red commit; the implementer blesses them in the commit "slice 060:
/// goldens for the NO_VEND format change" (R7). Index pages stay without
/// `NO_VEND` (the reference writer encodes them with the option off).
fn seq0_cases() -> Vec<(&'static str, &'static str, Model)> {
    vec![
        ("g-seq0", "g-seq0", seq0_input()),
        ("g-seq0-held", "g-seq0-held", seq0_held_input()),
    ]
}

#[test]
fn golden_g_seq0() {
    for (name, g1, m) in seq0_cases().into_iter().filter(|c| c.0 == "g-seq0") {
        golden(
            name,
            Some(g1),
            &m,
            lean(cfg(0, 0, 75, 128, 2)),
            Stored::WholeTable,
        );
    }
}

#[test]
fn golden_g_seq0_held() {
    for (name, g1, m) in seq0_cases().into_iter().filter(|c| c.0 == "g-seq0-held") {
        golden(
            name,
            Some(g1),
            &m,
            lean(cfg(0, 0, 75, 128, 2)),
            Stored::WholeTable,
        );
    }
}

/// Slice 060: the copied lean inputs hash to G1's golden files' input
/// lines (once blessed).
#[test]
fn golden_seq0_inputs_are_g1s() {
    for (name, g1, m) in seq0_cases() {
        let want = format!("input entries={} xxh3={:016x}", m.len(), input_hash(&m));
        assert_eq!(
            g1_input_line(g1),
            want,
            "{name}: the copied input drifted from G1's"
        );
    }
}

/// Slice 060: every checked-in lean table opens and reads back its input
/// at every level, and its footer records the stored seqs (min 0; the
/// golden inputs pass no original maximum, so `max_seq` is the stored
/// maximum: 0 for `g-seq0`).
#[test]
fn golden_seq0_tables_read_back_from_the_checked_in_files() {
    if bless() {
        return;
    }
    let c = lean(cfg(0, 0, 75, 128, 2));
    for (name, _, m) in seq0_cases() {
        let path = gtb2_path(name, "gtb");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "{name}: golden table {} is missing ({e}); the implementer blesses it (R7)",
                path.display()
            )
        });
        assert_eq!(bytes.len() % PAGE_SIZE, 0, "{name}: whole pages");
        let n = (bytes.len() / PAGE_SIZE) as u32;
        for k in levels() {
            let (fs, p) = fs_with_bytes(&bytes, &GOLDEN_ID);
            let t = Table2::open_with_kernels(&fs, &p, n, GOLDEN_ID, k)
                .unwrap_or_else(|e| panic!("{name}: level {}: open: {e}", k.level()));
            assert_eq!(t.footer().min_seq, 0, "{name}: footer min_seq");
            let want_max = m.entries().iter().map(|e| e.seq).max().unwrap();
            assert_eq!(t.footer().max_seq, want_max, "{name}: footer max_seq");
            check_table(
                &t,
                &m,
                &c,
                &format!("{name}: level {}", k.level()),
                &mut SimRng::new(9),
            );
        }
    }
}
