//! Slice 045, acceptance 6 (**unchanged**) and Contents 4 (hash reuse).
//!
//! - `an_8_mib_cache_holds_at_least_1936_pages`: the cache holds at least
//!   1,936 pages at 8 MiB (the head-to-head capacity), with `PAGE_CHARGE`
//!   as the new frame layout makes it (a guard). The exact counts of
//!   `g5_counts` are that file's own guard.
//! - `get_value_hashed_is_get_value_gap`: `Table2::get_value_hashed`
//!   with `key_hash(key)` gives the same result, value, reads, admissions
//!   and verifications as `get_value_gap`, for every key of random tables
//!   (present, absent, at random snapshots) at random gaps, from the same
//!   cache state.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use std::sync::Arc;

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE, Pages, Priority};
use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, Seq, key_hash};
use gluon_storage::table2::page_checks;

use g5_util::{G5Cache, absent_keys, inline_only, random_fixture, show};

#[test]
fn an_8_mib_cache_holds_at_least_1936_pages() {
    let fx = inline_only();
    let page = fx.donor().pages.values().next().cloned().expect("a page");
    let cache = Pages::for_pages(8 << 20);
    for i in 0..8_000u64 {
        cache.insert_with(1, i, Arc::clone(&page), PAGE_CHARGE, Priority::Normal);
    }
    let held = cache.entries();
    eprintln!(
        "8 MiB: {held} pages held (PAGE_CHARGE {PAGE_CHARGE} B, ENTRY_OVERHEAD {ENTRY_OVERHEAD} B, \
         {} shards)",
        cache.shards()
    );
    assert!(
        held >= 1_936,
        "an 8 MiB cache holds {held} pages, fewer than the 1,936 of the head-to-head \
         (PAGE_CHARGE {PAGE_CHARGE} B + ENTRY_OVERHEAD {ENTRY_OVERHEAD} B per page)"
    );
}

#[test]
fn get_value_hashed_is_get_value_gap() {
    for seed in getcpu_util::seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x0045_4A5E);
        let fx = random_fixture(&mut rng, &format!("seed {seed}"));
        let mut keys: Vec<Vec<u8>> = fx.entries.iter().map(|e| e.key.clone()).collect();
        keys.dedup();
        keys.extend(absent_keys(&fx, &mut rng, 20));
        let max_seq = fx.entries.iter().map(|e| e.seq).max().unwrap_or(1);
        let mut a = G5Cache::new();
        let mut b = G5Cache::new();
        for (op, k) in keys.iter().enumerate() {
            let snap: Seq = if rng.below(3) == 0 {
                1 + rng.below(max_seq + 1)
            } else {
                MAX_SEQ
            };
            let g = rng.below(5) as u8;
            if rng.below(10) == 0 {
                a.clear();
                b.clear();
            }
            let ctx = format!("{}: op {op}, {} at seq {snap}, gap {g}", fx.name, show(k));
            fx.log.take();
            a.clear_log();
            let c0 = page_checks();
            let mut out_a = Vec::new();
            let ra = fx.table.get_value_gap(k, snap, &mut a, &mut out_a, g);
            let checks_a = page_checks() - c0;
            let reads_a = fx.reads();
            b.clear_log();
            let c0 = page_checks();
            let mut out_b = Vec::new();
            let rb = fx
                .table
                .get_value_hashed(k, key_hash(k), snap, &mut b, &mut out_b, g);
            let checks_b = page_checks() - c0;
            let reads_b = fx.reads();
            assert_eq!(
                format!("{ra:?}"),
                format!("{rb:?}"),
                "{ctx}: get_value_hashed and get_value_gap disagree"
            );
            assert!(out_a == out_b, "{ctx}: the values differ");
            assert_eq!(reads_a, reads_b, "{ctx}: the reads differ");
            assert_eq!(a.inserts, b.inserts, "{ctx}: the admissions differ");
            assert_eq!(checks_a, checks_b, "{ctx}: the verifications differ");
        }
    }
}
