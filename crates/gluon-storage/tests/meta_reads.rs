//! Slice 050, acceptance 1: **the cliff is gone.** When a store's metadata
//! does not fit its share, a point get reads a few 4 KiB metadata pages
//! through the block cache and never reloads a table's whole region.
//!
//! Fixture: `meta_util::big` (about 40 tables of 1 MiB in one level,
//! `index_levels` 2). Each phase: one warm-up scan and 20K uniform gets of
//! present keys, then 20K measured gets, one reader; every table read is
//! logged and classified by the table's footer (`meta_util::classify`).
//! The resident reference is the same store at an unlimited share, with
//! the same cache.
//!
//! - 2×, warm (8 MiB): no read longer than one page touches any table's
//!   `[filter_first, footer)`; `full_loads`, `promotions`, `demotions` 0;
//!   reads/get and bytes/get within the reference + 0.05 (× 4,096);
//!   `meta_page_reads`/get ≤ 0.05.
//! - 2×, cold (64 pages) and off: every metadata read is exactly 4 KiB, at
//!   most `index_levels − 1 + filter_planes` a get; reads/get ≤ the
//!   reference + 2.0; no region read.
//! - Shells only, warm: as 2× warm.
//! - Below the shells: a get also reads at most one 8 KiB tail (one table
//!   is probed: one level), and nothing longer.
//! - Absent keys, 2× warm: reads/get ≤ the reference + 0.01, and no region
//!   read.
//!
//! Red on `main` through the 2× fixture: the table cache evicts whole
//! tables and reloads `[filter_first, footer)` on a miss.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_reads`.

mod meta_util;

use meta_util::named::{self, assert_no_long_meta_read, assert_warm, phase};
use meta_util::*;

#[test]
fn two_x_warm_reads_no_region() {
    named::reads_2x_warm();
}

#[test]
fn two_x_cold_reads_single_metadata_pages() {
    named::reads_2x_cold(Cache::Cold);
}

#[test]
fn two_x_cache_off_reads_single_metadata_pages() {
    named::reads_2x_cold(Cache::Off);
}

#[test]
fn shells_only_warm_is_as_two_x() {
    let s = big();
    let r = phase(s, Share::Unlimited, Cache::Warm, true, "reference, warm");
    let p = phase(s, Share::ShellsOnly, Cache::Warm, true, "shells only, warm");
    assert_warm(&p, &r, "shells only, warm");
}

#[test]
fn below_the_shells_reads_at_most_one_tail_a_get() {
    let s = big();
    let ctx = "below the shells, warm";
    let p = phase(s, Share::BelowShells, Cache::Warm, true, ctx);
    assert!(
        p.total.regions == 0 && p.total.odd_meta == 0,
        "{ctx}: {} region reads, {} other metadata reads; {:?}",
        p.total.regions,
        p.total.odd_meta,
        p.stats
    );
    let bound = s
        .tables
        .iter()
        .map(TableInfo::meta_pages_per_get)
        .max()
        .unwrap();
    for (n, g) in p.per_get.iter().enumerate() {
        assert!(
            g.tails <= 1 && g.meta_pages <= bound,
            "{ctx}: get {n}: {} tail reads (at most 1), {} metadata pages (at most {bound})",
            g.tails,
            g.meta_pages
        );
    }
    assert!(p.total.tails > 0, "{ctx}: fixture: no shell was reloaded");
}

#[test]
fn absent_keys_two_x_warm() {
    let s = big();
    let r = phase(s, Share::Unlimited, Cache::Warm, false, "reference, absent");
    let p = phase(s, Share::TwoX, Cache::Warm, false, "2x, absent");
    assert_no_long_meta_read(&p, "2x, absent");
    assert!(
        p.reads_per_get() <= r.reads_per_get() + 0.01,
        "2x, absent: {:.4} reads/get, the reference {:.4} (+0.01 allowed)",
        p.reads_per_get(),
        r.reads_per_get()
    );
}

/// The fixture is what the slice asks for: about 40 tables, `index_levels`
/// 2, and at 2× the metadata does not fit (so tables must page).
#[test]
fn fixture_shape() {
    let s = big();
    let one: u64 = s.tables.iter().map(TableInfo::implied).max().unwrap();
    eprintln!(
        "big: {} keys, {} tables, M = {} B ({} B a table at most implied)",
        s.n,
        s.tables.len(),
        s.m_full,
        one
    );
    assert!(
        s.m_full / 2 < s.m_full - one,
        "2x leaves room for every table"
    );
}
