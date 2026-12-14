//! Slice 044a, acceptance 4 (budget, `get` and `get_at`): **after every
//! op `g4_util::assert_charge` holds, and no read-through page is
//! resident.**
//!
//! - `every_get_admits_only_what_it_needs_and_keeps_the_charge`: the
//!   mixed store on an 8 MiB cache (nothing evicted), at each gap, keys in a
//!   seeded order (present, deleted, absent): each `get` adds exactly the
//!   cache entries the rule admits (the key page and the needed run pages
//!   it read, never a read-through page: `g5_util::engine::engine_check_get`)
//!   and the charge invariant holds after it.
//! - `a_64_page_cache_keeps_the_charge_after_every_op`: the same store on
//!   a cache of 64 pages, evicting all the time, at each gap: a seeded mix
//!   of `get`, `get_at` at a held snapshot and short scans; after every op
//!   the charge invariant holds, and a `get` adds at most as many entries
//!   as the key pages it visits and the pages its value needs.
//!
//! The allocation bounds are `g5_alloc.rs` (a counting allocator needs a
//! binary of its own).

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::collections::BTreeSet;

use gluon_storage::key::MAX_SEQ;

use g3d_util::PageClass2;
use g4_util::{PAGE_COST, Rng, absent, assert_charge};
use g5_util::engine::*;
use g5_util::*;

#[test]
fn every_get_admits_only_what_it_needs_and_keeps_the_charge() {
    let s = mixed_store("budget");
    let cache = 8 << 20;
    for seed in g5_seeds(2) {
        for g in GAPS {
            let ctx0 = format!("seed {seed}, gap {g}");
            let (db, log) = s.open(gap_opts(cache, g), &ctx0);
            let mut rng = Rng::new(seed);
            let mut resident: BTreeSet<(u32, PageClass2)> = BTreeSet::new();
            let n = s.keys.len() as u64;
            for i in 0..3_000u64 {
                let k = s.keys[rng.below(n) as usize].clone();
                let k = if rng.below(6) == 0 { absent(&k, i) } else { k };
                let ctx = format!("{ctx0}: op {i}");
                engine_check_get(&db, &log, &s, &k, &mut resident, g, &ctx);
                assert_charge(&db, cache, &ctx);
            }
            db.close().unwrap();
        }
    }
}

#[test]
fn a_64_page_cache_keeps_the_charge_after_every_op() {
    let s = mixed_store("budget, 64 pages");
    let cache = 64 * PAGE_COST;
    for seed in g5_seeds(2) {
        for g in GAPS {
            let ctx0 = format!("seed {seed}, gap {g}, 64 pages");
            let (db, _log) = s.open(gap_opts(cache, g), &ctx0);
            let snap = db.snapshot();
            let mut rng = Rng::new(seed ^ 0x64);
            let n = s.keys.len() as u64;
            for i in 0..4_000u64 {
                let ctx = format!("{ctx0}: op {i}");
                let k = s.keys[rng.below(n) as usize].clone();
                match rng.below(10) {
                    0 => {
                        let limit = 1 + rng.below(40) as usize;
                        g3c_util::check_scan(&db, &s.model, &k, None, limit, &ctx);
                    }
                    1 | 2 => {
                        g3c_util::check_gets_at(&db, &snap, &s.model, &[k], &ctx);
                    }
                    _ => {
                        let k = if rng.below(6) == 0 { absent(&k, i) } else { k };
                        let max = if reaches_table(&s, &k) {
                            let loc = locate(&s.live.table, &s.geo, &k, MAX_SEQ);
                            loc.visited.len() as u64
                                + loc
                                    .found
                                    .as_ref()
                                    .map_or(0, |f| needed_pages(f).len() as u64)
                        } else {
                            0
                        };
                        let e0 = db.cache_entries();
                        g3c_util::check_gets(&db, &s.model, &[k], &ctx);
                        let e1 = db.cache_entries();
                        assert!(
                            e1 <= e0 + max,
                            "{ctx}: a get added {} entries, more than the {max} key and \
                             needed pages it may admit",
                            e1 - e0
                        );
                    }
                }
                assert_charge(&db, cache, &ctx);
            }
            drop(snap);
            db.close().unwrap();
        }
    }
}
