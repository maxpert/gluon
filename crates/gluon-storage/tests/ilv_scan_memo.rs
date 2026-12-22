//! A scan over an interleaved table checks each shared value page once: it
//! remembers the page's hash (the memo) instead of hashing the page again
//! for the next key page. Counted by the check counter
//! (`table2::ilv_value_hashes`: one per value page hashed against a key
//! page's `rhash[j]`) and the cache trace.
//!
//! - `cached_forward_scan_hashes_and_admits_each_value_page_once` /
//!   `cached_reverse_scan_hashes_and_admits_each_value_page_once`: the
//!   uniform fixture (`tests/ilv_path_util`, 30 groups, each value page
//!   but the first group's shared with the next key page), a fresh 8 MiB
//!   block cache: one full `DbIter` scan hashes exactly as many pages as
//!   the table has value pages, and inserts each value page into the cache
//!   exactly once.
//! - `uncached_scan_hashes_once_per_buffer` (`named::uncached_rehash`): no
//!   cache: a page is hashed once per read buffer that lends it (the memo
//!   by buffer generation), so a shared page within one span is hashed
//!   once, and the carried page a new span reads again is hashed again.
//! - `shared_page_hashed_once_each_direction`: the boundary fixture
//!   (`tests/ilv_read_util`: page 2 covered by K0, K2, K3 and K4, the
//!   middle two wholly inside it), read by a direct table iterator
//!   (`Table2::iter`, one 64-page read of the 10 group pages): forward
//!   and in reverse, 3 hashes (pages 1, 2 and 7) and one read.
//! - `compaction_input_hashes_each_value_page_once`: `compact_all` over
//!   the boundary fixture hashes its input's value pages 3 times in all.
//! - `shared_page_disagreement_is_corruption` (`named::disagreement`): key
//!   pages that share a value page must agree on its hash (verify rule
//!   I8).
//!
//! Run: `cargo test -p gluon-storage --release --test ilv_scan_memo`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::table2::Table2;
use ilv_path_util::*;

/// One full cached scan (`reverse` or forward) of the uniform fixture on
/// a fresh cache: hashes equal the value pages, and each value page is
/// inserted once.
fn cached_full_scan(reverse: bool) {
    let what = if reverse {
        "cached reverse scan"
    } else {
        "cached forward scan"
    };
    let fx = fx_uniform(30, false);
    let (db, _log) = fx.open(|_| {});
    trace_start(&db);
    let h0 = hashes();
    let got = if reverse {
        scan_rev(&db, None).map(|v| (v, model_back(&fx.model, None)))
    } else {
        scan_fwd(&db, None).map(|v| (v, model_from(&fx.model, None)))
    }
    .unwrap_or_else(|e| panic!("{what}: {e}"));
    let h = hashes() - h0;
    assert!(got.0 == got.1, "{what}: the scan returns the model");
    let vp = fx.value_pages();
    assert_eq!(
        h,
        vp.len() as u64,
        "{what}: each value page hashed exactly once"
    );
    let mut runs: BTreeMap<u32, u32> = BTreeMap::new();
    for (p, c, _) in inserts(&db, fx.cache_id()) {
        if c == 1 {
            *runs.entry(p).or_default() += 1;
        }
    }
    let want: BTreeMap<u32, u32> = vp.iter().map(|&p| (p, 1)).collect();
    assert_eq!(runs, want, "{what}: each value page admitted exactly once");
}

#[test]
fn cached_forward_scan_hashes_and_admits_each_value_page_once() {
    cached_full_scan(false);
}

#[test]
fn cached_reverse_scan_hashes_and_admits_each_value_page_once() {
    cached_full_scan(true);
}

#[test]
fn uncached_scan_hashes_once_per_buffer() {
    ilv_path_util::named::uncached_rehash();
}

#[test]
fn shared_page_hashed_once_each_direction() {
    let (fs, model) = boundary_store();
    let t = verify_util::sim_tables(&fs).remove(0);
    let gp = u64::from(t.footer.group_pages);
    assert_eq!(gp, 10, "fixture: 10 group pages");
    let log = LogFs::over(verify_util::arc(&fs));
    let tab = Table2::open(&log.arc(), &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("open the table: {e}"));
    for reverse in [false, true] {
        let dir = if reverse { "reverse" } else { "forward" };
        log.clear();
        let h0 = hashes();
        let mut it = tab.iter();
        if reverse {
            it.seek_to_last()
                .unwrap_or_else(|e| panic!("{dir}: seek_to_last: {e}"));
        }
        let mut n = 0;
        loop {
            let step = if reverse { it.prev() } else { it.next() };
            match step.unwrap_or_else(|e| panic!("{dir}: {e}")) {
                Some(e) => {
                    assert_eq!(
                        model.get(e.key).map(Vec::as_slice),
                        Some(e.value),
                        "{dir}: {}",
                        show(e.key)
                    );
                    n += 1;
                }
                None => break,
            }
        }
        let h = hashes() - h0;
        assert_eq!(n, model.len(), "{dir}: every entry");
        let reads: Vec<Io> = log
            .take()
            .into_iter()
            .filter(|r| r.offset / (PAGE as u64) < gp)
            .collect();
        assert_eq!(
            reads.len(),
            1,
            "{dir}: fixture: one direct read holds the group region: {reads:?}"
        );
        assert_eq!(
            h, 3,
            "{dir}: pages 1, 2 and 7 hashed once each (page 2 has four covering key pages, \
             page 7 two)"
        );
    }
}

#[test]
fn compaction_input_hashes_each_value_page_once() {
    let (fs, model) = boundary_store();
    let db = open(&fs, opts(ilv(4))).unwrap_or_else(|e| panic!("open: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("load: {e}"));
    let h0 = hashes();
    db.compact_all()
        .unwrap_or_else(|e| panic!("compact_all: {e}"));
    let h = hashes() - h0;
    assert_eq!(
        h, 3,
        "a compaction input hashes pages 1, 2 and 7 once each (one direct span)"
    );
    for (k, v) in &model {
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "get {}", show(k));
    }
}

#[test]
fn shared_page_disagreement_is_corruption() {
    ilv_path_util::named::disagreement();
}
