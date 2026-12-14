//! Slice 047, acceptance 1 (**unchanged results**) and 8 (**unchanged**:
//! the cache's page count at 8 MiB, scans and `multi_get`).
//!
//! - **Table level** ([`fused_find_matches_get_tagged`], F and S): for
//!   every key page of five fixtures (at least 200 pages: keys of 0 to 24
//!   bytes under `cp_len` 0 to 16, 1 KiB keys of `FF` bytes, head ties,
//!   `CONT_NEXT` chains, tombstones, inline, run and large values), every
//!   key on the page and absent keys, at every snapshot that matters and at
//!   every SIMD level this CPU has: the fused probe of the verifier
//!   (`page::testing::fused_check`) answers as `KeyPageView::get` (the K3
//!   search `get_tagged` runs), names the last entry as the needle and as
//!   the separator exactly when they are, and accepts exactly the pages
//!   the verifier accepts. `GLUON_SIMD=scalar` changes only the process
//!   kernels; this test runs every level itself.
//! - **Engine** ([`db_matches_the_model`]): `get`, `get_at`, `multi_get`
//!   and a full scan against a model, with the cache off, at 8 pages and
//!   on; an empty memtable, a full one and sealed ones; snapshots at every
//!   version of three hot keys; absent keys; key lengths 0 to 24 and
//!   1,024, prefixes 0 to 16, head ties; tombstones, inline, run and large
//!   values. Seeds: `GLUON_GETPATH_SEEDS` (default 2).
//! - **Cache size** ([`an_8_mib_cache_holds_at_least_1936_pages`]).
//!
//! Scans and `multi_get` are checked for their results here; their read
//! counts are pinned by the existing `g5_counts` and `scan_merge_*`
//! targets, which this slice keeps green.
//!
//! Before the slice, the engine tests pass (they pin today's answers) and
//! the table-level test fails at the `todo!` of `fused_check`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test getpath_differential`.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

use g4_util::{PAGE_COST, Region, Store, all_inline, capacity_pages};
use getpath_util::named;
use getpath_util::seeds;

#[test]
fn fused_find_matches_get_tagged() {
    named::fused_find_matches_get_tagged();
}

#[test]
fn db_matches_the_model() {
    for seed in seeds(2) {
        named::db_matches_the_model(seed);
    }
}

/// Acceptance 8: an 8 MiB cache holds at least 1,936 pages, by its
/// charge and in the engine (one key of every group of a store of more
/// than 2,400 key pages read once through it).
#[test]
fn an_8_mib_cache_holds_at_least_1936_pages() {
    let cache = 8u64 << 20;
    assert!(
        capacity_pages(cache) >= 1_936,
        "an 8 MiB cache holds {} pages of {PAGE_COST} B",
        capacity_pages(cache)
    );
    let s = Store::build("getpath 8 MiB", &[Region::new("m", 84_000, all_inline)]);
    assert!(
        s.geo.groups() >= 2_400,
        "test bug: {} groups",
        s.geo.groups()
    );
    let (db, _log) = s.open(g4_util::read_opts(cache), "getpath 8 MiB");
    for o in 0..s.geo.groups() {
        let k = &s.keys_of(o)[0];
        let got = db.get(k).unwrap();
        assert!(got.as_ref() == s.model.get(k), "group {o}: a wrong value");
    }
    let n = db.cache_entries();
    assert!(
        n >= 1_936,
        "the 8 MiB cache holds {n} pages after reading {} key pages",
        s.geo.groups()
    );
    g4_util::assert_charge(&db, cache, "8 MiB");
    db.close().unwrap();
}
