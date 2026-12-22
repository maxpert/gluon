//! Opening a table, reads through a warm cache, and the filter pages:
//!
//! - `Table2::open` is exactly two reads through `Fs` (the footer page,
//!   then `[filter_first, footer)`), for tables with one and many key
//!   pages, filter pages and index levels; a file whose length is not
//!   `pages × 4096` is refused before any read.
//! - A cache hit runs no checksum and no page validation: `table2::page_checks`
//!   does not move, and no read is made; `KeyPageView::trusted` answers as the
//!   verified view.
//! - `GF2`: the written plane's bits equal `GF1`'s for the same keys;
//!   readers accept tables written in 1, 2 and 4 planes.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::path::Path;
use std::sync::Arc;

use g3a_util::*;
use gluon_storage::testing::build_filter;

/// Builds `m` under `o` into a counting `SimFs` file.
fn counted(m: &Model, o: &Table2Options) -> (CountFs, Arc<dyn Fs>, std::path::PathBuf, u32) {
    let (pages, meta) = build_pages(m, o, ID, scalar(), "counted");
    let (inner, path) = fs_with(&pages, &ID);
    let cfs = CountFs::new(inner);
    let fs = cfs.arc();
    (cfs, fs, path, meta.pages)
}

fn open_models() -> Vec<(String, Model, Table2Options)> {
    let mut one = Model::default();
    one.put(b"k", 1, Kind::Value, b"v");
    vec![
        ("one entry".into(), one, topts_co(0, 0)),
        (
            "mixed, two filter pages".into(),
            random_model(0x0038_0003, Shape::TenantEntityId, 400, 0, 0, true),
            Table2Options {
                groups: cfg_co(0, 0),
                filter_millibits_per_key: 100_000,
            },
        ),
        ("deep index".into(), named::deep_model(), topts_co(0, 0)),
        (
            "random 16 B, C = 512".into(),
            random_model(4, Shape::Random16, 2000, 512, 0, false),
            topts_co(512, 0),
        ),
    ]
}

#[test]
fn open_is_exactly_two_reads() {
    for (name, m, o) in open_models() {
        let want = ref_table(&m, &o, ID, 1);
        for k in levels() {
            let (cfs, fs, path, n) = counted(&m, &o);
            let before = cfs.reads.get();
            let t = Table2::open_with_kernels(&fs, &path, n, ID, k)
                .unwrap_or_else(|e| panic!("{name}: open: {e}"));
            assert_eq!(
                cfs.reads.get() - before,
                2,
                "{name}: level {}: open must be exactly 2 reads (footer, then \
                 [filter_first, footer)); index levels {}, filter pages {}",
                k.level(),
                want.footer.index_levels,
                want.footer.filter_pages_per_plane
            );
            assert_eq!(t.footer(), &want.footer, "{name}: footer");
            // The fence and the filter need no further read.
            let r0 = cfs.reads.get();
            for key in m.0.keys().take(50) {
                let _ = t.fence_get(key, MAX_SEQ);
                let _ = t.fence_seek(key);
                assert!(t.may_contain(key_hash(key)), "{name}: filter");
            }
            for i in 0..t.footer().key_pages {
                let _ = t.group(i);
                let _ = t.group_last(i);
            }
            assert_eq!(
                cfs.reads.get(),
                r0,
                "{name}: the fence and filter read nothing"
            );
            // Descent reads nothing either: open holds the index pages.
            let key = m.0.keys().next().unwrap();
            t.descend(key, MAX_SEQ).unwrap();
            assert_eq!(cfs.reads.get(), r0, "{name}: descent reads nothing");
        }
    }
}

#[test]
fn open_refuses_a_wrong_length_before_any_read() {
    let m = random_model(8, Shape::Sequential, 300, 0, 0, false);
    let o = topts_co(0, 0);
    let (pages, meta) = build_pages(&m, &o, ID, scalar(), "length");
    let n = meta.pages;
    for (what, bytes, claim) in [
        (
            "one page short",
            pages[..n as usize - 1].as_flattened().to_vec(),
            n,
        ),
        (
            "one byte short",
            pages.as_flattened()[..n as usize * PAGE_SIZE - 1].to_vec(),
            n,
        ),
        (
            "one byte long",
            [pages.as_flattened(), &[0u8][..]].concat(),
            n,
        ),
        (
            "manifest one page more",
            pages.as_flattened().to_vec(),
            n + 1,
        ),
        (
            "manifest one page less",
            pages.as_flattened().to_vec(),
            n - 1,
        ),
        ("manifest 0 pages", pages.as_flattened().to_vec(), 0),
    ] {
        let (inner, path) = fs_with_bytes(&bytes, &ID);
        let cfs = CountFs::new(inner);
        let fs = cfs.arc();
        let r = no_panic(|| Table2::open(&fs, &path, claim, ID).map(|_| ()))
            .unwrap_or_else(|p| panic!("{what}: open panicked: {p}"));
        assert!(is_corruption(&r), "{what}: {r:?}");
        assert_eq!(
            cfs.reads.get(),
            0,
            "{what}: open read before checking the length"
        );
    }
}

#[test]
fn open_of_a_missing_file_is_an_io_error() {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).unwrap();
    let r = Table2::open(&fs, &table_path(&ID), 3, ID);
    assert!(matches!(r, Err(Error::Io(_))), "{r:?}");
}

#[test]
fn a_cache_hit_runs_no_checksum_and_no_read() {
    for (name, m, o) in open_models() {
        for k in levels() {
            let (cfs, fs, path, n) = counted(&m, &o);
            let t = Table2::open_with_kernels(&fs, &path, n, ID, k).unwrap();
            let mut cache = PageCache::new();
            let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
            // Warm: every key page and run page a get touches.
            let c0 = page_checks();
            for key in &keys {
                get_owned(&t, key, MAX_SEQ, &mut cache).unwrap();
            }
            assert!(
                page_checks() > c0,
                "{name}: level {}: cold gets verify pages",
                k.level()
            );
            // Hot: no checksum, no page validation, no read (large extents aside: they
            // are not cached, so only keys without one are read here).
            let hot: Vec<&Vec<u8>> = keys
                .iter()
                .filter(|key| {
                    !matches!(m.get(key, MAX_SEQ), Some((_, Kind::Value, ref v)) if v.len() > RUN_VALUE_MAX)
                })
                .collect();
            let c1 = page_checks();
            let r1 = cfs.reads.get();
            for key in &hot {
                let got = get_owned(&t, key, MAX_SEQ, &mut cache).unwrap();
                assert_eq!(got, m.get(key, MAX_SEQ), "{name}: hot get");
            }
            assert_eq!(
                page_checks(),
                c1,
                "{name}: level {}: a cache hit ran a page check",
                k.level()
            );
            assert_eq!(
                cfs.reads.get(),
                r1,
                "{name}: level {}: a cache hit read",
                k.level()
            );
        }
    }
}

#[test]
fn trusted_view_answers_as_the_verified_view_without_a_check() {
    let m = g2_util::edge_model(512, 0);
    let o = topts_co(512, 0);
    let (pages, _) = build_pages(&m, &o, ID, scalar(), "trusted");
    let mut rng = SimRng::new(0x7E57);
    for k in levels() {
        let t = open_ok(&pages, ID, k, "trusted");
        let ctx = t.context();
        for ord in 0..t.footer().key_pages {
            let g = t.group(ord).unwrap();
            let page = &pages[g.page as usize];
            let c0 = page_checks();
            let v = KeyPageView::parse_with_kernels(page, g.page, &ctx, k).unwrap();
            assert!(page_checks() > c0, "parse_with_kernels counts a check");
            let c1 = page_checks();
            let tv = KeyPageView::trusted(page, g.page, k);
            assert_eq!(page_checks(), c1, "trusted ran a check");
            assert_eq!(
                (
                    tv.len(),
                    tv.page_no(),
                    tv.flags(),
                    tv.run_pages(),
                    tv.run_len(),
                    tv.all_run()
                ),
                (
                    v.len(),
                    v.page_no(),
                    v.flags(),
                    v.run_pages(),
                    v.run_len(),
                    v.all_run()
                ),
                "page {}: header",
                g.page
            );
            let es: Vec<PageEntry> = (0..v.len()).map(|i| v.entry(i)).collect();
            for (i, e) in es.iter().enumerate() {
                assert_eq!(&tv.entry(i), e, "page {}: entry {i}", g.page);
                assert_eq!(tv.value(i), v.value(i), "page {}: value {i}", g.page);
            }
            let others: Vec<Vec<u8>> = m.0.keys().cloned().collect();
            for p in g2_util::probes(&es, &others, &mut rng) {
                assert_eq!(tv.seek(&p), v.seek(&p), "seek");
                assert_eq!(tv.find(&p), v.find(&p), "find");
                for s in [MAX_SEQ, 1_000, 5] {
                    assert_eq!(tv.get(&p, s), v.get(&p, s), "get");
                }
            }
            assert_eq!(page_checks(), c1, "the trusted view's searches ran a check");
        }
    }
}

#[test]
fn gf2_plane_bits_equal_gf1() {
    for (name, m, o) in open_models() {
        let (pages, meta) = build_pages(&m, &o, ID, scalar(), &name);
        let f = &meta.footer;
        assert_eq!(f.filter_planes, 1, "{name}: the writer emits one plane");
        let hashes: Vec<u64> = m.0.keys().map(|k| key_hash(k)).collect();
        let gf1 = build_filter(&hashes, o.filter_millibits_per_key);
        let nb = le32(&gf1, 4);
        assert_eq!(f.filter_blocks, nb, "{name}: n_blocks");
        assert_eq!(f.filter_pages_per_plane, nb.div_ceil(126), "{name}: pages");
        for b in 0..nb as usize {
            let page = &pages[(f.filter_first + b as u32 / 126) as usize];
            let slot = 0x20 + 32 * (b % 126);
            assert_eq!(
                &page[slot..slot + 32],
                &gf1[0x40 + 32 * b..0x40 + 32 * b + 32],
                "{name}: block {b}"
            );
        }
        // The reference's hash is the engine's key hash.
        for k in m.0.keys().take(8) {
            assert_eq!(xxh3(k, SEED_TABLE), key_hash(k));
        }
    }
}

#[test]
fn readers_accept_one_two_and_four_planes() {
    let m = random_model(0x0038_0003, Shape::TenantEntityId, 400, 0, 0, true);
    let o = Table2Options {
        groups: cfg_co(0, 0),
        filter_millibits_per_key: 100_000,
    };
    for planes in [1u8, 2, 4] {
        let rt = ref_table(&m, &o, ID, planes);
        for k in levels() {
            let ctx = format!("{planes} planes: level {}", k.level());
            let t = open_ok(&rt.pages, ID, k, &ctx);
            assert_eq!(t.footer(), &rt.footer, "{ctx}: footer");
            check_table(&t, &m, &o.groups, &ctx, &mut SimRng::new(u64::from(planes)));
        }
    }
}
