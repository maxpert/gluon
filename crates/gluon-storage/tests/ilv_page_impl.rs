//! Slice IL1 (design 06 §I.2.3): implementer's tests, beside the frozen
//! `ilv_page_format` and `ilv_page_hostile`.
//!
//! - The run-page checks of a runs table (`verify_run_page` on `KeyPage`
//!   and `KeyPageView`) refuse an ILV key page with `Corruption`: its
//!   `rhash` is by covered page, so "run page `j`" means nothing there
//!   (`covered_hash` is the ILV accessor; ILV value pages are checked from
//!   IL4 on).
//! - `KeyPageView::trusted` sizes `rhash` by `covered` (the head read from
//!   the page): on pages filled to `0xFE8`, with `head > 0` and `head ==
//!   0`, it reads every entry and the ILV range as the verified view does.

mod ilv_page_util;

use ilv_page_util::*;

fn full_pages() -> Vec<(&'static str, PageSpec)> {
    vec![
        (
            "head > 0",
            fill_to_end(PageSpec::new(9, Vec::new()).at(2, 1000), None),
        ),
        (
            "head == 0",
            fill_to_end(PageSpec::new(9, Vec::new()).at(0, 0), None),
        ),
    ]
}

#[test]
fn run_page_checks_refuse_an_ilv_page() {
    for (what, s) in full_pages() {
        let e = encode(&s);
        assert_eq!(e.offs.end, PAYLOAD_END, "test bug: {what}");
        let cx = ctx(true, s.last_page() + 1);
        let kp = parse_key_page(&e.page, s.page_no, &cx).unwrap();
        for (j, (_, pg)) in e.value_pages.iter().enumerate() {
            let j = j as u32;
            assert_eq!(kp.covered_hash(j), Some(xxh3(pg, SEED_FILE)), "{what}");
            assert!(
                matches!(kp.verify_run_page(j, pg), Err(Error::Corruption(_))),
                "{what}: KeyPage::verify_run_page({j}) on an ILV page"
            );
            for k in levels() {
                let v = KeyPageView::parse_with_kernels(&e.page, s.page_no, &cx, k).unwrap();
                assert!(
                    matches!(v.verify_run_page(j, pg), Err(Error::Corruption(_))),
                    "{what}: KeyPageView::verify_run_page({j}) at {}",
                    k.level()
                );
            }
        }
    }
}

#[test]
fn trusted_view_of_a_full_ilv_page_reads_as_verified() {
    for (what, s) in full_pages() {
        let e = encode(&s);
        let cx = ctx(true, s.last_page() + 1);
        for k in levels() {
            let v = KeyPageView::parse_with_kernels(&e.page, s.page_no, &cx, k).unwrap();
            let t = KeyPageView::trusted(&e.page, s.page_no, k);
            let w = format!("{what} at {}", k.level());
            assert_eq!(t.len(), s.entries.len(), "{w}: trusted len");
            assert_eq!(t.ilv(), v.ilv(), "{w}: ilv()");
            assert_eq!(t.run_pages(), v.run_pages(), "{w}: run_pages");
            let covered = v.ilv().unwrap().covered;
            assert_eq!(covered as usize, s.covered(), "{w}: covered");
            for j in 0..covered + 1 {
                assert_eq!(t.covered_page(j), v.covered_page(j), "{w}: page {j}");
                assert_eq!(t.covered_hash(j), v.covered_hash(j), "{w}: hash {j}");
            }
            for i in 0..v.len() {
                assert_eq!(t.entry(i), v.entry(i), "{w}: entry {i}");
            }
        }
    }
}
