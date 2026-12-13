//! The bodies of the tests that slice 038's canaries name (acceptance 6).
//! Each is a plain function that panics on failure; the test files call it
//! from a `#[test]`, and `g3a_canary.rs` calls it with each planted bug and
//! requires it to fail.
//!
//! | Planted bug (`page::canary::Canary`) | Named test |
//! |---|---|
//! | `MissingContNext`: a builder that forgets `CONT_NEXT` | [`many_versions_iterator_differential`] (`g3a_versions`) |
//! | `DescentNoLevelCheck`: descent without the level check | [`descent_rejects_a_self_naming_index_page`] (`g3a_hostile`) |
//! | `RunFromIndex`: `run` taken from the index, not the page | [`index_run_must_match_the_header`] (`g3a_hostile`) |

use std::cell::Cell;

use super::*;

/// 2,000 versions of one key between keys of 3 versions, at `C` = 0 and
/// 512: the key spans many key pages, each linked by `CONT_NEXT` and
/// `CONT_PREV`. Through the iterator and through `get` at snapshots inside
/// the run of versions, the table equals the model (design 03 §1.8: "a
/// builder that forgets `CONT_NEXT` must fail the table-iterator
/// differential test").
pub fn many_versions_iterator_differential() {
    let mut rng = SimRng::new(0x2000);
    let mut m = Model::default();
    for k in [b"aaa".as_slice(), b"zzz"] {
        for v in 0..3u64 {
            m.put(k, 10 + v, Kind::Value, &value_bytes(&mut rng, 40));
        }
    }
    for v in 0..2000u64 {
        let len = [0usize, 1, 40, 100, 700][(v % 5) as usize];
        if v % 37 == 0 {
            m.put(b"hot", 1_000 + v, Kind::Tombstone, &[]);
        } else {
            m.put(b"hot", 1_000 + v, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    for (c, o) in [(0usize, 0usize), (512, 0)] {
        let ctx = format!("2,000 versions (C, O) = ({c}, {o})");
        let o_ = topts_co(c, o);
        let (pages, meta) = build_pages(&m, &o_, ID, scalar(), &ctx);
        assert!(
            meta.footer.key_pages >= 8,
            "{ctx}: test bug: only {} key pages",
            meta.footer.key_pages
        );
        let t = open_ok(&pages, ID, scalar(), &ctx);
        let all = scan_all(&t).unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let want = m.entries();
        assert_eq!(all.len(), want.len(), "{ctx}: entries");
        for (i, (g, w)) in all.iter().zip(&want).enumerate() {
            assert!(
                g.0 == w.key && g.1 == w.seq && g.2 == w.kind && g.3 == w.value,
                "{ctx}: entry {i} differs"
            );
        }
        let mut cache = PageCache::new();
        for s in [MAX_SEQ, 2_999, 2_500, 1_700, 1_001, 1_000, 999, 12, 9] {
            let got = get_owned(&t, b"hot", s, &mut cache)
                .unwrap_or_else(|e| panic!("{ctx}: get(hot, {s}): {e}"));
            assert_eq!(got, m.get(b"hot", s), "{ctx}: get(hot, {s})");
        }
    }
}

/// 700 keys of 1,012 bytes with 8-byte values: at `C` = 0 an index of
/// four or five levels (three or four separators per index page).
pub fn deep_model() -> Model {
    let mut g = inputs::Mix(0x0038_0001);
    let mut m = Model::default();
    for k in 0..700u32 {
        let mut key = format!("deep/{k:06}/").into_bytes();
        key.extend(g.bytes(1000).iter().map(|b| b'a' + b % 26));
        m.put(&key, 10 + u64::from(k), Kind::Value, &g.bytes(8));
    }
    m
}

/// A table whose index has at least three levels (long keys), so that a
/// level 1 page `P` is neither the root nor level 0; returns it with `P`'s
/// position (`levels[1][j]`) such that `[P, P + n)` lies inside the index
/// region.
pub fn deep_index_table() -> (RefTable, usize) {
    let o = topts_co(0, 0);
    let t = ref_table(&deep_model(), &o, ID, 1);
    assert!(
        t.levels.len() >= 3,
        "test bug: {} index levels, want 3 or more",
        t.levels.len()
    );
    let root = t.footer.index_root;
    let j = t.levels[1]
        .iter()
        .position(|p| p.page_no + p.entries.len() as u32 - 1 <= root)
        .expect("test bug: no level 1 page whose children fit the index region");
    (t, j)
}

/// Design 03 §1.6 and §1.8: an index page whose `aux` names itself. Its
/// children `[P, P + n)` lie inside the index region, so only the level
/// check (a child of a level 1 page has `ilevel` 0) stops descent from
/// visiting `P` again. Descent must return `Corruption` after at most
/// `index_levels` fetches; the fetcher panics after 64 (a loop).
pub fn descent_rejects_a_self_naming_index_page() {
    let (mut t, j) = deep_index_table();
    t.levels[1][j].aux = t.levels[1][j].page_no;
    t.reencode_index_and_footer();
    let p = t.levels[1][j].page_no;
    let ctx = IndexContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        group_pages: t.footer.group_pages,
        index_first: t.footer.index_first,
        index_pages: t.footer.index_pages,
        index_levels: t.footer.index_levels,
    };
    // The keys routed through P: its own separators.
    let probes: Vec<(Vec<u8>, Seq)> = t.levels[1][j]
        .entries
        .iter()
        .map(|e| (e.key.clone(), e.seq))
        .collect();
    let pages = &t.pages;
    for k in levels() {
        for (key, seq) in &probes {
            let fetched = Cell::new(0u32);
            let mut fetch = |no: u32| -> Result<&PageBuf, Error> {
                fetched.set(fetched.get() + 1);
                assert!(
                    fetched.get() <= 64,
                    "descent through the self-naming page {p} fetched 64 pages: it loops"
                );
                pages
                    .get(no as usize)
                    .ok_or_else(|| Error::Corruption(format!("test fetcher: no page {no}")))
            };
            let r = descend(&ctx, &mut fetch, key, *seq, k);
            assert!(
                is_corruption(&r),
                "level {}: descent through the self-naming index page {p}: {r:?}",
                k.level()
            );
            assert!(
                fetched.get() <= u32::from(ctx.index_levels),
                "level {}: descent fetched {} pages, more than index_levels {}",
                k.level(),
                fetched.get(),
                ctx.index_levels
            );
        }
    }
}

/// A table at `C` = 0 with several groups that have runs, two of them
/// (`i`, `i + 1`) on the same level 0 page with `run ≥ 1` each.
pub fn runs_table() -> (Model, RefTable, usize) {
    let mut rng = SimRng::new(0x0038_0002);
    let mut m = Model::default();
    for k in 0..400u32 {
        let len = 100 + rng.below(500) as usize;
        m.put(
            format!("run/{k:05}").as_bytes(),
            100 + u64::from(k),
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let o = topts(cfg(0, 0, 75, 0, 2));
    let t = ref_table(&m, &o, ID, 1);
    let refs = &t.region.refs;
    let i = (0..refs.len() - 1)
        .find(|&i| {
            refs[i].run >= 1
                && refs[i + 1].run >= 1
                && refs[i].run < 64
                && level0_slot(&t, i).0 == level0_slot(&t, i + 1).0
        })
        .expect("test bug: no two adjacent groups with runs on one level 0 page");
    (m, t, i)
}

/// Design 04 §1.8 "Group position" and §1.9's canary "a reader that takes
/// `run_pages` from the index and not the header": level 0 gives child `i`
/// one run page more and child `i + 1` one less, so the tiling still ends
/// at `group_pages` and open accepts the table. A `get` of child `i`'s keys
/// reads the right key page, whose header disagrees with the index's
/// `run`: `Corruption`.
pub fn index_run_must_match_the_header() {
    let (m, mut t, i) = runs_table();
    let (pj, e) = level0_slot(&t, i);
    t.levels[0][pj].entries[e].value[0] += 1;
    t.levels[0][pj].entries[e + 1].value[0] -= 1;
    t.reencode_index_and_footer();
    let first = t.region.partition[i].start;
    let key = t.region.entries[first].key.clone();
    assert!(m.0.contains_key(&key));
    for k in levels() {
        let tb = open_ok(&t.pages, ID, k, "run from index");
        let mut cache = PageCache::new();
        let r = no_panic(|| get_owned(&tb, &key, MAX_SEQ, &mut cache))
            .unwrap_or_else(|p| panic!("level {}: get panicked: {p}", k.level()));
        assert!(
            is_corruption(&r),
            "level {}: a get through a level 0 entry whose run disagrees with the \
             key page's header must be Corruption, got {r:?}",
            k.level()
        );
    }
}
