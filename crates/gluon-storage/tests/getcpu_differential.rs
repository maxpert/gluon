//! Slice 045: the seeded differential of the point path through
//! recycled frames, against a `BTreeMap`-style model (guards: they pass on
//! the 044a code and must stay green).
//!
//! - **Table level** ([`table_gets_through_recycled_frames_match_the_model`]):
//!   a random table (`g5_util::random_fixture`: every value class, `FF`
//!   keys, the empty key, 1,024-byte keys, many versions), random keys
//!   (present, absent, at random snapshots) at random gaps, through three
//!   caches on one thread: the cache off (every page the table reads
//!   becomes its spare), a cache the test empties at random, and one that
//!   keeps everything. Every answer equals the model, and every resident
//!   page holds the file's bytes.
//! - **Engine level** ([`engine_reads_through_recycled_frames_match_the_model`]):
//!   the mixed store at a random gap and a cache of 0, 16 or 64 pages:
//!   random `get`, `get_at`, `multi_get` and `scan` against the model, and
//!   the charge invariant after each burst.
//! - The canary targets [`cold_gets_through_recycled_frames_match_the_model`]
//!   and [`engine_gets_through_evicted_frames_match_the_model`]
//!   (`getcpu_util::named`).
//!
//! `GLUON_GETCPU_SEEDS` (default 8) sets the seeds, `GLUON_GETCPU_SEED`
//! replays one; every failure message names its seed.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use gluon_storage::Db;
use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, Seq};

use g4_util::{PAGE_COST, Rng, absent, assert_charge};
use g5_util::engine::*;
use g5_util::{G5Cache, absent_keys, ok_or_corruption, random_fixture, run_get, show};
use getcpu_util::named::check_answer_at;
use getcpu_util::*;

#[test]
fn table_gets_through_recycled_frames_match_the_model() {
    for seed in seeds(8) {
        let mut rng = SimRng::new(seed ^ 0x0045_D1FF);
        let fx = random_fixture(&mut rng, &format!("seed {seed}"));
        let mut keys: Vec<Vec<u8>> = fx.entries.iter().map(|e| e.key.clone()).collect();
        keys.dedup();
        keys.extend(absent_keys(&fx, &mut rng, 20));
        let max_seq = fx.entries.iter().map(|e| e.seq).max().unwrap_or(1);
        on_fresh_thread(|| {
            let mut off = DropCache::default();
            let mut churn = G5Cache::new();
            let mut keep = G5Cache::new();
            for op in 0..600 {
                let k = &keys[rng.below(keys.len() as u64) as usize];
                let snap: Seq = if rng.below(3) == 0 {
                    1 + rng.below(max_seq + 1)
                } else {
                    MAX_SEQ
                };
                let g = rng.below(5) as u8;
                let ctx = format!(
                    "{}: op {op}, get {} at seq {snap}, gap {g}",
                    fx.name,
                    show(k)
                );
                let mut out = Vec::new();
                let r = fx.table.get_value_gap(k, snap, &mut off, &mut out, g);
                check_answer_at(&fx, k, snap, r, &out, &format!("{ctx} (cache off)"));
                if rng.below(8) == 0 {
                    churn.clear();
                }
                for (name, c) in [("churn", &mut churn), ("keep", &mut keep)] {
                    let ctx = format!("{ctx} ({name})");
                    let got = run_get(&fx, c, k, snap, g, &ctx);
                    assert!(
                        ok_or_corruption(&fx, &got, k, snap, &ctx),
                        "{ctx}: an intact table gave Corruption"
                    );
                }
                if op % 50 == 49 {
                    assert_resident_is_the_file(&mut churn, &fx, false, &ctx);
                    assert_resident_is_the_file(&mut keep, &fx, false, &ctx);
                }
            }
        });
    }
}

#[test]
fn engine_reads_through_recycled_frames_match_the_model() {
    let s = mixed_store("getcpu differential");
    for seed in seeds(8) {
        let mut rng = Rng::new(seed ^ 0x0045_00E9);
        let g = [0u8, 1, 4][rng.below(3) as usize];
        let pages = [0u64, 16, 64][rng.below(3) as usize];
        let cache = pages * PAGE_COST;
        let ctx = format!("seed {seed}: gap {g}, cache {pages} pages");
        let (db, _log) = s.open(gap_opts(cache, g), &ctx);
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

#[test]
fn cold_gets_through_recycled_frames_match_the_model() {
    getcpu_util::named::cold_gets_through_recycled_frames_match_the_model();
}

#[test]
fn engine_gets_through_evicted_frames_match_the_model() {
    getcpu_util::named::engine_gets_through_evicted_frames_match_the_model();
}
