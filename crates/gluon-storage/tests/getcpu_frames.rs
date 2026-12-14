//! Slice 045, acceptance 1 (**no copy**) and Contents 1: a point miss
//! that reads a single page reads it straight into the cache frame that
//! holds it, verifies it there and admits that frame; a multi-page read
//! (a whole group, a longer cluster) goes into one aligned scratch and
//! copies each page it admits into a frame once, its read-through pages
//! never. Every `CachedPage` holds its bytes in a 4 KiB-aligned frame,
//! scans' pages included.
//!
//! Table level: `Table2::get_value_gap` through a `G5Cache` (it keeps
//! every page it is given), on a table opened through
//! `getcpu_util::AddrFs`, which logs each read's destination address.
//!
//! - [`a_cold_key_page_read_alone_is_admitted_in_the_frame_it_was_read_into`]
//! - [`a_cold_one_page_run_cluster_is_admitted_in_the_frame_it_was_read_into`]
//! - [`a_whole_group_read_copies_each_admitted_page_once_and_read_through_pages_never`]
//! - [`a_multi_page_run_cluster_copies_each_admitted_page_once`]
//! - [`scan_pages_are_held_in_aligned_frames_with_the_files_bytes`]
//!
//! The copy counts come from `pipeline::testing::page_copies()`, which
//! counts in debug builds only (`None` in release): in a release build
//! those tests check the addresses and alignment alone.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use gluon_storage::key::MAX_SEQ;
use gluon_storage::pipeline::testing::page_copies;
use gluon_storage::table2::{PAGE_SIZE, Table2};

use g3d_util::PageClass2;
use g5_util::{
    Fixture, G5Cache, big_runs, inline_only, is_inline, is_run, keys_where, run_pages_of, show,
    small_runs, want_of,
};
use getcpu_util::named::check_answer;
use getcpu_util::*;

/// One `get_value_gap` on `t` (opened through `addr`): its reads, the
/// pages it admitted, and the copies counted meanwhile (`None` in
/// release builds). The answer is checked against the model.
struct Got {
    reads: Vec<AddrRead>,
    inserted: Vec<(u32, PageClass2)>,
    copies: Option<u64>,
}

fn get(
    fx: &Fixture,
    t: &Table2,
    addr: &AddrFs,
    cache: &mut G5Cache,
    key: &[u8],
    g: u8,
    ctx: &str,
) -> Got {
    addr.take();
    cache.clear_log();
    let c0 = page_copies();
    let mut out = Vec::new();
    let r = t.get_value_gap(key, MAX_SEQ, cache, &mut out, g);
    let copies = page_copies().zip(c0).map(|(a, b)| a - b);
    check_answer(fx, key, r, &out, ctx);
    Got {
        reads: addr.take(),
        inserted: cache.inserts.iter().map(|&(p, c, _)| (p, c)).collect(),
        copies,
    }
}

/// The frame rule for one `get`: each admitted page lies in a 4 KiB-aligned
/// frame; a page a single-page read moved is admitted in that read's
/// buffer; a page a multi-page read moved is admitted in a frame outside
/// that read's buffer (copied out of it). Returns the copies the rule
/// allows: one per page admitted from a multi-page read.
fn check_frames(fx: &Fixture, cache: &mut G5Cache, got: &Got, ctx: &str) -> u64 {
    let id = fx.id.object_id;
    let mut copies = 0;
    for &(p, c) in &got.inserted {
        let page = resident_page(cache, id, p, c)
            .unwrap_or_else(|| panic!("{ctx}: page {p} ({c:?}) admitted but not resident"));
        let a = addr_of(&page);
        assert!(
            a.is_multiple_of(PAGE_SIZE),
            "{ctx}: page {p} ({c:?}) admitted in a frame at {a:#x}, not 4 KiB-aligned"
        );
        let read = got
            .reads
            .iter()
            .find(|r| {
                let (first, n) = r.pages();
                first <= p && u64::from(p) < u64::from(first) + n
            })
            .unwrap_or_else(|| panic!("{ctx}: page {p} admitted, but no read moved it"));
        let (first, n) = read.pages();
        if n == 1 {
            assert_eq!(
                a, read.dest,
                "{ctx}: page {p} ({c:?}), read alone at {:#x}, admitted at {a:#x}: \
                 a single-page read must be admitted in the frame it was read into \
                 (no copy)",
                read.dest
            );
        } else {
            assert!(
                !read.holds(a),
                "{ctx}: page {p} ({c:?}) admitted inside the buffer of the {n}-page read \
                 from page {first}: a multi-page read's admitted pages are copied into \
                 frames of their own"
            );
            copies += 1;
        }
    }
    copies
}

/// `got.copies` (debug builds) equals `want`.
fn check_copies(got: &Got, want: u64, ctx: &str) {
    if let Some(c) = got.copies {
        assert_eq!(
            c, want,
            "{ctx}: {c} pages copied into frames, want {want} (one per page admitted from \
             a multi-page read; none for a single-page read or a read-through page); \
             reads {:?}, admitted {:?}",
            got.reads, got.inserted
        );
    }
}

#[test]
fn a_cold_key_page_read_alone_is_admitted_in_the_frame_it_was_read_into() {
    let fx = inline_only();
    on_fresh_thread(|| {
        let (t, addr) = open_addr(&fx);
        let mut cache = G5Cache::new();
        let mut cases = 0;
        for o in (0..fx.geo.groups()).step_by(2) {
            let p = fx.geo.page[o as usize];
            let keys = fx.keys_of(o);
            let k = &keys[keys.len() / 2];
            let g = (o % 3) as u8;
            let ctx = format!(
                "{}: group {o} (key page {p}), get {} at gap {g}",
                fx.name,
                show(k)
            );
            let got = get(&fx, &t, &addr, &mut cache, k, g, &ctx);
            let reads: Vec<(u32, u64)> = got.reads.iter().map(AddrRead::pages).collect();
            assert_eq!(
                reads,
                vec![(p, 1)],
                "{ctx}: test bug: not one cold page read"
            );
            assert_eq!(got.inserted, vec![(p, PageClass2::Key)], "{ctx}: admitted");
            let want = check_frames(&fx, &mut cache, &got, &ctx);
            assert_eq!(want, 0);
            check_copies(&got, 0, &ctx);
            cases += 1;
        }
        assert!(cases >= 8, "test bug: {cases} cases");
        assert_resident_is_the_file(&mut cache, &fx, true, &fx.name);
    });
}

#[test]
fn a_cold_one_page_run_cluster_is_admitted_in_the_frame_it_was_read_into() {
    // R = 2 at gap 0: a group with a run of 2 pages is not read whole, so
    // its key page is read alone, then each run value's pages in clusters.
    let fx = small_runs(2);
    let donor = fx.donor();
    let cands: Vec<(u32, Vec<u8>)> = keys_where(&fx, |f| is_run(f) && run_pages_of(f) == 1)
        .into_iter()
        .filter(|(o, _)| fx.geo.len[*o as usize] - 1 == 2)
        .collect();
    assert!(cands.len() >= 20, "test bug: {} candidates", cands.len());
    on_fresh_thread(|| {
        let (t, addr) = open_addr(&fx);
        let mut cases = [0; 2];
        let mut last_group = None;
        for (o, k) in cands.iter().step_by(3) {
            if last_group == Some(*o) {
                continue;
            }
            last_group = Some(*o);
            let p = fx.geo.page[*o as usize];
            let q = fx
                .locate(k, MAX_SEQ)
                .found
                .map(|f| g5_util::needed_pages(&f))
                .unwrap();
            let q = q[0];
            for key_cached in [false, true] {
                let mut cache = G5Cache::new();
                if key_cached {
                    donor.seed(&mut cache, [(p, PageClass2::Key)]);
                }
                let ctx = format!(
                    "{}: group {o}, get {} (value on run page {q}), key page {}",
                    fx.name,
                    show(k),
                    if key_cached { "cached" } else { "cold" }
                );
                let got = get(&fx, &t, &addr, &mut cache, k, 0, &ctx);
                let reads: Vec<(u32, u64)> = got.reads.iter().map(AddrRead::pages).collect();
                let want_reads = if key_cached {
                    vec![(q, 1)]
                } else {
                    vec![(p, 1), (q, 1)]
                };
                assert_eq!(reads, want_reads, "{ctx}: test bug: the reads");
                assert!(
                    got.inserted.contains(&(q, PageClass2::Run)),
                    "{ctx}: run page {q} not admitted: {:?}",
                    got.inserted
                );
                let want = check_frames(&fx, &mut cache, &got, &ctx);
                assert_eq!(want, 0);
                check_copies(&got, 0, &ctx);
                assert_resident_is_the_file(&mut cache, &fx, true, &ctx);
                cases[usize::from(key_cached)] += 1;
            }
        }
        assert!(cases.iter().all(|&c| c >= 5), "test bug: cases {cases:?}");
    });
}

#[test]
fn a_whole_group_read_copies_each_admitted_page_once_and_read_through_pages_never() {
    // R = 2 at gap 1: a group with a run of 2 pages is read whole (3
    // pages) on a key-page miss.
    let fx = small_runs(2);
    let groups = fx.groups_with_run(2);
    assert!(groups.len() >= 6, "test bug");
    let inline: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_inline);
    let run1: Vec<(u32, Vec<u8>)> = keys_where(&fx, |f| is_run(f) && run_pages_of(f) == 1);
    let run2: Vec<(u32, Vec<u8>)> = keys_where(&fx, |f| is_run(f) && run_pages_of(f) == 2);
    on_fresh_thread(|| {
        let (t, addr) = open_addr(&fx);
        let mut cases = [0; 3];
        for &o in &groups {
            let p = fx.geo.page[o as usize];
            for (kind, set) in [&inline, &run1, &run2].into_iter().enumerate() {
                let Some((_, k)) = set.iter().find(|(g, _)| *g == o) else {
                    continue;
                };
                let mut cache = G5Cache::new();
                let ctx = format!(
                    "{}: group {o} (key page {p}), get {} (case {kind})",
                    fx.name,
                    show(k)
                );
                let got = get(&fx, &t, &addr, &mut cache, k, 1, &ctx);
                let reads: Vec<(u32, u64)> = got.reads.iter().map(AddrRead::pages).collect();
                assert_eq!(
                    reads,
                    vec![(p, 3)],
                    "{ctx}: test bug: not a whole-group read"
                );
                // The key page and the value's run pages (0, 1 or 2).
                assert_eq!(
                    got.inserted.len(),
                    1 + kind,
                    "{ctx}: admitted {:?}",
                    got.inserted
                );
                let want = check_frames(&fx, &mut cache, &got, &ctx);
                assert_eq!(want, 1 + kind as u64, "{ctx}");
                check_copies(&got, want, &ctx);
                assert_resident_is_the_file(&mut cache, &fx, true, &ctx);
                cases[kind] += 1;
            }
        }
        assert!(cases.iter().all(|&c| c >= 2), "test bug: cases {cases:?}");
    });
}

#[test]
fn a_multi_page_run_cluster_copies_each_admitted_page_once() {
    // Long runs; the key page cached, so the value's pages are read in
    // clusters of 2 to 4 pages (one read at gap 4: no page of the value is
    // cached).
    let fx = big_runs();
    let donor = fx.donor();
    let keys = keys_where(&fx, |f| is_run(f) && run_pages_of(f) >= 2);
    assert!(keys.len() >= 20, "test bug");
    on_fresh_thread(|| {
        let (t, addr) = open_addr(&fx);
        let mut cases = 0;
        for (o, k) in keys.iter().step_by(5) {
            let p = fx.geo.page[*o as usize];
            let f = fx.locate(k, MAX_SEQ).found.unwrap();
            let pages = run_pages_of(&f) as u64;
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(p, PageClass2::Key)]);
            let ctx = format!(
                "{}: group {o}, get {} ({pages} run pages)",
                fx.name,
                show(k)
            );
            let got = get(&fx, &t, &addr, &mut cache, k, 4, &ctx);
            let reads: Vec<(u32, u64)> = got.reads.iter().map(AddrRead::pages).collect();
            assert_eq!(reads.len(), 1, "{ctx}: test bug: reads {reads:?}");
            assert_eq!(reads[0].1, pages, "{ctx}: test bug: reads {reads:?}");
            let want = check_frames(&fx, &mut cache, &got, &ctx);
            assert_eq!(want, pages, "{ctx}");
            check_copies(&got, pages, &ctx);
            assert_resident_is_the_file(&mut cache, &fx, true, &ctx);
            cases += 1;
        }
        assert!(cases >= 4, "test bug: {cases} cases");
    });
}

#[test]
fn scan_pages_are_held_in_aligned_frames_with_the_files_bytes() {
    // Contents 2: scans' inserts use the same frames.
    for fx in [small_runs(2), inline_only()] {
        let mut cache = G5Cache::new();
        let mut n = 0u64;
        {
            let mut it = fx.table.iter_cached(&mut cache);
            it.seek(&[])
                .unwrap_or_else(|e| panic!("{}: seek: {e}", fx.name));
            while it
                .next()
                .unwrap_or_else(|e| panic!("{}: next: {e}", fx.name))
                .is_some()
            {
                n += 1;
            }
        }
        assert_eq!(n, fx.entries.len() as u64, "{}: entries scanned", fx.name);
        assert!(
            !cache.resident().is_empty(),
            "{}: test bug: the scan admitted nothing",
            fx.name
        );
        assert_resident_is_the_file(&mut cache, &fx, true, &format!("{} (scan)", fx.name));
        // And the gets served from those pages.
        for (i, e) in fx.entries.iter().enumerate().step_by(11) {
            let mut out = Vec::new();
            let r = fx
                .table
                .get_value_gap(&e.key, e.seq, &mut cache, &mut out, 1);
            let want = want_of(&fx.entries, &e.key, e.seq);
            let f = r.unwrap_or_else(|err| panic!("{}: get {i}: {err}", fx.name));
            assert_eq!(
                f.map(|f| f.seq),
                want.as_ref().map(|w| w.0),
                "{}: get {i}",
                fx.name
            );
            assert!(
                out == want.map(|w| w.2).unwrap_or_default(),
                "{}: get {i}: value",
                fx.name
            );
        }
    }
}

#[test]
fn spare_pages_is_4() {
    // Ruling 1: up to 4 uncharged spare frames per thread.
    assert_eq!(gluon_storage::pipeline::SPARE_PAGES, 4);
}
