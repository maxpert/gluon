//! Slice 050: the per-part metadata breakdown of one table at the 10M
//! shape, and item T's keep rule (ruling 8).
//!
//! **The shape:** one table of 500K keys of 16 + 100 B (the 10M cell's
//! 20 tables of about 500K keys each; 50K in debug builds), built by the
//! engine (`compact_all` into one table) on a `SimFs`, opened with
//! `Table2::open`.
//!
//! - `per_part_breakdown` prints the filter pages, the index pages, and
//!   the decoded part (`resident_bytes` less the pages read at open:
//!   level 0's columns and keys, and the fence), with each share of the
//!   Full charge. It asserts only the identity the parts come from (it
//!   passes on `main`; the numbers go in the report).
//! - `item_t_trims_the_full_form` is T's keep rule: the Full form drops
//!   the raw index pages, so `resident_bytes` falls by exactly the index
//!   pages from `main`'s (measured below), and by at least 15%. Red on
//!   `main`. If T is dropped under ruling 8, this test goes with it (the
//!   maintainer rules).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_parts -- --nocapture`.

mod meta_util;

use std::sync::{Arc, OnceLock};

use gluon_storage::fs::Fs;
use gluon_storage::table2::Table2;

use meta_util::*;

/// `Table2::resident_bytes()` of the release shape's table on `main`
/// (`a072cfa`), measured by `per_part_breakdown`: 638,976 B of filter
/// pages (38.6%), 241,664 B of index pages (14.6%), 776,452 B decoded
/// (46.9%).
const MAIN_RESIDENT_BYTES: u64 = 1_657_092;

struct Parts {
    t: TableInfo,
    resident: u64,
    filter: u64,
    index: u64,
    region: u64,
}

fn parts() -> &'static Parts {
    static P: OnceLock<Parts> = OnceLock::new();
    P.get_or_init(|| {
        let n = if RELEASE { 500_000 } else { 50_000 };
        let s = build("ten_m_shape", n, key, 100, 256 << 20, false);
        assert_eq!(s.tables.len(), 1, "fixture: one table");
        let t = s.tables[0].clone();
        let fs: Arc<dyn Fs> = Arc::new(s.fork());
        let table = Table2::open(&fs, &t.path, t.pages, t.identity).unwrap();
        let filter = u64::from(t.planes) * u64::from(t.filter_ppp) * PS;
        let index = u64::from(t.index_pages) * PS;
        let region = u64::from(t.pages - 1 - t.filter_first) * PS;
        Parts {
            resident: table.resident_bytes(),
            t,
            filter,
            index,
            region,
        }
    })
}

#[test]
fn per_part_breakdown() {
    let p = parts();
    let t = &p.t;
    let pct = |b: u64| 100.0 * b as f64 / p.resident as f64;
    eprintln!(
        "10M shape, one table: {} pages, {} key pages, index_levels {}, planes {}",
        t.pages, t.key_pages, t.index_levels, t.planes
    );
    eprintln!("  resident_bytes (Full)   {:>10} B", p.resident);
    eprintln!(
        "  filter pages            {:>10} B ({:.1}%)",
        p.filter,
        pct(p.filter)
    );
    eprintln!(
        "  index pages             {:>10} B ({:.1}%)",
        p.index,
        pct(p.index)
    );
    let decoded = p.resident.saturating_sub(p.region);
    eprintln!(
        "  decoded (level 0, fence) {:>9} B ({:.1}%)",
        decoded,
        pct(decoded)
    );
    eprintln!("  region read at open     {:>10} B", p.region);
    assert_eq!(
        p.filter + p.index,
        p.region,
        "the region is the filter and index pages"
    );
    assert!(
        p.resident >= p.region,
        "resident_bytes {} below the region {}",
        p.resident,
        p.region
    );
}

#[test]
fn item_t_trims_the_full_form() {
    let p = parts();
    if !RELEASE {
        eprintln!("item T: the keep rule is checked on the release shape only");
        return;
    }
    assert_eq!(
        p.resident,
        MAIN_RESIDENT_BYTES - p.index,
        "item T: resident_bytes should be main's {MAIN_RESIDENT_BYTES} B less the {} B of \
         index pages",
        p.index
    );
    assert!(
        p.resident * 100 <= MAIN_RESIDENT_BYTES * 85,
        "item T: the Full charge fell by {:.1}%, below the 15% keep rule",
        100.0 - 100.0 * p.resident as f64 / MAIN_RESIDENT_BYTES as f64
    );
}
