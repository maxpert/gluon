//! Slice 035 (G2), acceptance 4 (search) and the in-place reader's reads:
//! K2 page seek and K3 point search on built pages, at every level, against
//! a linear scan of G1's decoded entries; the view's entries, value
//! locations and header numbers against G1's; K15 over a page's `rend`
//! against the per-entry oracle.
//!
//! The corpus (`g2_util::search_corpus`): shape 3 at 16, 32 and 64 keys per
//! entity at `tie_min_fill` 0, 75 and 100; 300 versions of one key (long
//! `SAME_KEY` runs, `CONT_PREV` and `CONT_NEXT` pages); a 100-entry head tie
//! run over 7 groups; a full page of 256 entries; D03 §1.8's edge keys;
//! random models of each shape; a 64-page group and values ending on run
//! page boundaries. Probes: every key, its neighbours, keys of other pages,
//! the empty key and 1,100 bytes of `FF`.
//!
//! Levels: every `SimdLevel::available()`, iterated inside each test.
//! Seeds: `GLUON_G2_SEEDS` (default 1) or `GLUON_G2_SEED`.

mod g1_util;
mod g2_util;

use g1_util::*;
use g2_util::named;
use g2_util::*;

#[test]
fn k2_seek_equals_lower_bound() {
    named::k2_seek_equals_lower_bound();
}

#[test]
fn k3_find_and_get_equal_linear_scan() {
    named::k3_find_and_get_equal_linear_scan();
}

#[test]
fn search_corpus_has_what_acceptance_4_names() {
    // Test-bug guards, from G1's parser alone: tie runs that cross a group,
    // SAME_KEY runs, CONT_PREV and CONT_NEXT pages, a full page, and every
    // tie_min_fill setting.
    let pages = named::search_pages(0);
    let longest = pages
        .iter()
        .map(|(kp, _)| longest_head_tie(&kp.page))
        .max()
        .unwrap_or(0);
    assert!(longest >= 64, "a head tie run of 64 or more, got {longest}");
    let cont_prev = pages
        .iter()
        .filter(|(kp, _)| hdr(&kp.page).flags & CONT_PREV != 0)
        .count();
    let cont_next = pages
        .iter()
        .filter(|(kp, _)| hdr(&kp.page).flags & CONT_NEXT != 0)
        .count();
    assert!(
        cont_prev >= 2 && cont_next >= 2,
        "CONT pages: prev {cont_prev}, next {cont_next}"
    );
    let same_key_run = pages.iter().any(|(kp, _)| {
        let es = decoded(kp).entries().to_vec();
        es.windows(17).any(|w| w[1..].iter().all(|e| e.same_key))
    });
    assert!(same_key_run, "a SAME_KEY run longer than a group");
    assert!(
        pages.iter().any(|(kp, _)| hdr(&kp.page).n == 256),
        "a page of 256 entries"
    );
    for tie in [0, 75, 100] {
        for per in [16, 32, 64] {
            let name = format!("entities {per}/entity tie {tie}");
            assert!(
                pages.iter().any(|(kp, _)| kp.name.contains(&name)),
                "corpus has {name}"
            );
        }
    }
    // tie_min_fill changes the pages of shape 3 (the corpus is not three
    // copies of one layout).
    let m = entity_model(32, 64, 100);
    assert_ne!(
        oracle_sizes(&m, &cfg(0, 0, 0, 128, 2)),
        oracle_sizes(&m, &cfg(0, 0, 75, 128, 2)),
        "tie 0 and 75 partition shape 3 differently"
    );
}

#[test]
fn view_reads_equal_g1_decoded_entries_at_every_level() {
    for seed in g2_seeds(1) {
        for (kp, _) in named::search_pages(seed) {
            let d = decoded(&kp);
            let es = d.entries();
            for k in levels() {
                let v = view_at(&kp, k);
                let lv = k.level();
                let n =
                    no_panic(|| v.len()).unwrap_or_else(|e| panic!("{}: {lv}: len: {e}", kp.name));
                assert_eq!(n, es.len(), "{}: {lv}: len", kp.name);
                assert_eq!(v.page_no(), kp.page_no, "{}: {lv}: page_no", kp.name);
                assert_eq!(v.flags(), d.flags(), "{}: {lv}: flags", kp.name);
                assert_eq!(v.run_pages(), d.run_pages(), "{}: {lv}: run_pages", kp.name);
                assert_eq!(v.run_len(), d.run_len(), "{}: {lv}: run_len", kp.name);
                assert_eq!(
                    v.all_run(),
                    es.iter().all(|e| e.kind == ValueKind::Run),
                    "{}: {lv}: all_run",
                    kp.name
                );
                for (i, e) in es.iter().enumerate() {
                    assert_eq!(&v.entry(i), e, "{}: {lv}: entry {i}", kp.name);
                    assert_eq!(v.value(i), e.value, "{}: {lv}: value {i}", kp.name);
                }
                assert!(std::ptr::eq(v.kernels(), k), "{}: {lv}: kernels", kp.name);
            }
        }
    }
}

#[test]
fn all_run_is_derived_from_the_kinds() {
    // A key-only page of non-empty values at C = 0 is all RunValue; one
    // empty value or one tombstone makes it not.
    let mut m = Model::default();
    let mut rng = SimRng::new(8);
    for i in 0..20u32 {
        m.put(
            format!("r{i:03}").as_bytes(),
            100 + u64::from(i),
            Kind::Value,
            &value_bytes(&mut rng, 50),
        );
    }
    let c = cfg_co(0, 0);
    let all = key_page_cases("all run", &build(&m, &c, "all run"), &c);
    let mut m2 = m.clone();
    m2.put(b"r005x", 500, Kind::Value, &[]);
    let one_empty = key_page_cases("one empty", &build(&m2, &c, "one empty"), &c);
    let mut m3 = m.clone();
    m3.put(b"r005x", 500, Kind::Tombstone, &[]);
    let one_tomb = key_page_cases("one tombstone", &build(&m3, &c, "one tombstone"), &c);
    for k in levels() {
        assert!(
            view_at(&all[0], k).all_run(),
            "level {}: all RunValue",
            k.level()
        );
        assert!(
            !view_at(&one_empty[0], k).all_run(),
            "level {}: an empty value",
            k.level()
        );
        assert!(
            !view_at(&one_tomb[0], k).all_run(),
            "level {}: a tombstone",
            k.level()
        );
    }
}

#[test]
fn k15_wanted_pages_on_built_pages() {
    // Every key page with a run, under masks: none, all, alternating, a
    // contiguous slice, single entries, random.
    for seed in g2_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x6215);
        let mut checked = 0;
        for (kp, _) in named::search_pages(seed) {
            let es = decoded(&kp).entries().to_vec();
            let n = es.len();
            let mut masks = vec![
                [0u64; 4],
                [u64::MAX; 4],
                [0x5555_5555_5555_5555; 4],
                [0xAAAA_AAAA_AAAA_AAAA; 4],
                [
                    rng.next_u64(),
                    rng.next_u64(),
                    rng.next_u64(),
                    rng.next_u64(),
                ],
            ];
            for _ in 0..4 {
                let a = rng.below(n as u64) as usize;
                let b = a + rng.below((n - a) as u64) as usize;
                let mut m = [0u64; 4];
                for i in a..=b {
                    m[i / 64] |= 1 << (i % 64);
                }
                masks.push(m);
            }
            for i in [0, n / 2, n - 1] {
                let mut m = [0u64; 4];
                m[i / 64] |= 1 << (i % 64);
                masks.push(m);
            }
            if hdr(&kp.page).run_pages > 0 {
                checked += 1;
            }
            for k in levels() {
                let v = view_at(&kp, k);
                for (mi, m) in masks.iter().enumerate() {
                    let got = no_panic(|| v.wanted_pages(m)).unwrap_or_else(|e| {
                        panic!(
                            "{}: level {}: wanted_pages panicked: {e}",
                            kp.name,
                            k.level()
                        )
                    });
                    assert_eq!(
                        got,
                        o_wanted(&es, m),
                        "{}: level {}: mask {mi} {m:x?}",
                        kp.name,
                        k.level()
                    );
                }
            }
        }
        assert!(checked >= 10, "test bug: only {checked} pages with runs");
    }
}

#[test]
fn view_verify_run_page_equals_g1() {
    // Each run page of each group: as built, with one flipped byte, given
    // in the wrong slot, and indices past the run.
    for seed in g2_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x62F1);
        for (kp, _) in named::search_pages(seed) {
            if kp.run.is_empty() {
                continue;
            }
            let d = decoded(&kp);
            let rp = kp.run.len() as u32;
            let mut cases: Vec<(String, u32, PageBuf)> = Vec::new();
            for (j, p) in kp.run.iter().enumerate() {
                cases.push((format!("run page {j}"), j as u32, *p));
                let mut f = *p;
                let at = rng.below(4096) as usize;
                f[at] ^= 1 << rng.below(8);
                cases.push((format!("run page {j} byte {at} flipped"), j as u32, f));
                cases.push((
                    format!("run page {j} in slot {}", (j + 1) % rp as usize),
                    (j as u32 + 1) % rp,
                    *p,
                ));
            }
            for j in [rp, 64, u32::MAX] {
                cases.push((format!("index {j}"), j, kp.run[0]));
            }
            for (what, j, page) in &cases {
                let want = d.verify_run_page(*j, page);
                for k in levels() {
                    let v = view_at(&kp, k);
                    let got = no_panic(|| v.verify_run_page(*j, page)).unwrap_or_else(|e| {
                        panic!("{}: level {}: {what}: panicked: {e}", kp.name, k.level())
                    });
                    assert_eq!(
                        got.is_ok(),
                        want.is_ok(),
                        "{}: level {}: {what}: got {got:?}, G1 {want:?}",
                        kp.name,
                        k.level()
                    );
                    if got.is_err() {
                        assert!(
                            is_corruption(&got),
                            "{}: level {}: {what}: {got:?}",
                            kp.name,
                            k.level()
                        );
                    }
                }
            }
        }
    }
}
