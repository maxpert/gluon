//! The seeded differential of the point path through recycled page buffers,
//! against a `BTreeMap` model.
//!
//! - [`engine_reads_through_recycled_frames_match_the_model`]: the mixed store
//!   with a cache of 0, 16 or 64 pages: random `get`, `get_at`, `multi_get` and
//!   `scan` against the model, and the cache's capacity after each burst.
//! - [`engine_gets_through_evicted_frames_match_the_model`]: `get` on a cache of
//!   16 pages that evicts all the time.
//!
//! `GLUON_GETCPU_SEEDS` (default 8) sets the seeds, `GLUON_GETCPU_SEED`
//! replays one; every failure message names its seed.

mod g3c_util;
mod g4_util;
mod g5_util;

use gluon_storage::Db;

use g3c_util::show;
use g4_util::{
    PAGE_COST, Region, Rng, Store, absent, all_short, assert_charge, quarter_long, read_opts,
};
use g5_util::mixed_store;

#[test]
fn engine_reads_through_recycled_frames_match_the_model() {
    let s = mixed_store("getcpu differential");
    for seed in g3c_util::seeds("GLUON_GETCPU_SEEDS", "GLUON_GETCPU_SEED", 8) {
        let mut rng = Rng::new(seed ^ 0x0045_00E9);
        let pages = [0u64, 16, 64][rng.below(3) as usize];
        let cache = pages * PAGE_COST;
        let ctx = format!("seed {seed}: cache {pages} pages");
        let (db, _log) = s.open(read_opts(cache), &ctx);
        let snap = db.snapshot();
        let n = s.keys.len() as u64;
        for burst in 0..6 {
            for op in 0..400 {
                let ctx = format!("{ctx}: burst {burst}, op {op}");
                let k = s.keys[rng.below(n) as usize].clone();
                match rng.below(10) {
                    0..=5 => {
                        let k = if rng.below(6) == 0 { absent(&k, op) } else { k };
                        let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                        assert!(got.as_ref() == s.model.get(&k), "{ctx}: get {}", show(&k));
                    }
                    6 | 7 => {
                        let got = db
                            .get_at(&snap, &k)
                            .unwrap_or_else(|e| panic!("{ctx}: get_at: {e}"));
                        assert!(
                            got.as_ref() == s.model.get(&k),
                            "{ctx}: get_at {}",
                            show(&k)
                        );
                    }
                    8 => {
                        let batch: Vec<Vec<u8>> = (0..1 + rng.below(20))
                            .map(|_| s.keys[rng.below(n) as usize].clone())
                            .collect();
                        let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                        let got = db
                            .multi_get(&refs)
                            .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
                        for (k, v) in batch.iter().zip(&got) {
                            assert!(v.as_ref() == s.model.get(k), "{ctx}: multi_get {}", show(k));
                        }
                    }
                    _ => {
                        let limit = 1 + rng.below(300) as usize;
                        let got = db
                            .scan(&k, None, limit)
                            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
                        let want = g3c_util::model_scan(&s.model, &k, None, limit);
                        assert!(got == want, "{ctx}: scan from {} limit {limit}", show(&k));
                    }
                }
            }
            assert_charge(&db, cache, &format!("{ctx}: after burst {burst}"));
        }
        drop(snap);
        close(db, &ctx);
    }
}

fn close(db: Db, ctx: &str) {
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// `Db::get` on a 16-page cache in steady eviction (so the engine hands
/// evicted frames back as spares), on one thread, over frames of short
/// values and mixed ones, three shuffled passes: every answer equals the model,
/// and the cache stays within its capacity.
#[test]
fn engine_gets_through_evicted_frames_match_the_model() {
    let s = Store::build(
        "getcpu engine recycle",
        &[
            Region::new("a", 1_500, all_short),
            Region::new("b", 1_200, quarter_long),
        ],
    );
    let cache = 16 * PAGE_COST;
    let o = read_opts(cache);
    let (db, _log) = s.open(o, "getcpu engine recycle");
    let mut rng = Rng::new(0x045);
    let n = s.keys.len() as u64;
    for pass in 0..3 {
        for op in 0..s.keys.len() {
            let k = &s.keys[rng.below(n) as usize];
            let ctx = format!("pass {pass}, op {op}, get {}", show(k));
            let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert!(
                got.as_ref() == s.model.get(k),
                "{ctx}: got {:?} B, want {:?} B",
                got.as_ref().map(Vec::len),
                s.model.get(k).map(Vec::len)
            );
        }
        assert_charge(&db, cache, &format!("after pass {pass}"));
    }
    g3c_util::check_gets(&db, &s.model, &s.keys, "the last pass, in key order");
    db.close().unwrap();
}
