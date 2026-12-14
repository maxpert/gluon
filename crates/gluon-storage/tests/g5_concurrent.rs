//! Slice 044a, acceptance 5 (`get`): **8 threads of `get` and `get_at`,
//! with scans and compactions running, on a 64-page cache, at `g` = 1 and
//! 4: every result equals the model, and the charge equals the resident
//! pages at quiescence.**
//!
//! The store is the mixed store of the engine-level counts (one L0 table:
//! inline groups, groups with short runs read whole, long runs, empty
//! values, tombstones), opened at the gap. Eight reader threads run seeded
//! mixes of `get` (present and absent keys), `get_at` at a snapshot taken
//! before the threads start, and short scans. A ninth thread rewrites
//! chunks of the store with the same answers (each live key put again
//! with its value, each deleted key deleted again), flushes, and so
//! triggers compactions (`Background::Inline`: they run on that thread,
//! beside the readers), and now and then runs `Db::compact`. So tables are
//! replaced, and their pages leave the cache, while the readers run; the
//! model never changes. The threads start together at a barrier; nothing
//! sleeps.
//!
//! At quiescence (every thread joined): `g4_util::assert_charge`, then
//! every key read once more, and the invariant again.
//!
//! `GLUON_G5_SEEDS` (default 2) sets the seeds, `GLUON_G5_SEED` replays
//! one; the seed and the thread are in every failure message.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::sync::Barrier;

use gluon_storage::{Db, Snapshot};

use g4_util::{PAGE_COST, Rng, Store, absent, assert_charge};
use g5_util::engine::*;
use g5_util::*;

const READERS: usize = 8;
const OPS: usize = 2_500;

fn reader(db: &Db, s: &Store, snap: &Snapshot, seed: u64, t: usize, start: &Barrier) {
    let mut rng = Rng::new(seed * 1_000 + t as u64);
    let n = s.keys.len() as u64;
    start.wait();
    for op in 0..OPS {
        let ctx = format!("seed {seed}, reader {t}, op {op}");
        let k = s.keys[rng.below(n) as usize].clone();
        match rng.below(100) {
            0..=59 => {
                let k = if rng.below(8) == 0 {
                    absent(&k, op as u64)
                } else {
                    k
                };
                let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                assert!(
                    got.as_ref() == s.model.get(&k),
                    "{ctx}: get {}: got {:?} B, want {:?} B",
                    show(&k),
                    got.as_ref().map(Vec::len),
                    s.model.get(&k).map(Vec::len)
                );
            }
            60..=89 => {
                let got = db
                    .get_at(snap, &k)
                    .unwrap_or_else(|e| panic!("{ctx}: get_at: {e}"));
                assert!(
                    got.as_ref() == s.model.get(&k),
                    "{ctx}: get_at {}: got {:?} B, want {:?} B",
                    show(&k),
                    got.as_ref().map(Vec::len),
                    s.model.get(&k).map(Vec::len)
                );
            }
            _ => {
                let limit = 1 + rng.below(60) as usize;
                let got = db
                    .scan(&k, None, limit)
                    .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
                let want = g3c_util::model_scan(&s.model, &k, None, limit);
                assert!(got == want, "{ctx}: scan from {} limit {limit}", show(&k));
            }
        }
    }
}

/// Rewrites the store chunk by chunk with the same answers, flushing (and
/// so compacting) after each chunk.
fn rewriter(db: &Db, s: &Store, seed: u64, start: &Barrier) {
    let mut rng = Rng::new(seed ^ 0xC0_FFEE);
    start.wait();
    for round in 0..10u64 {
        let ctx = format!("seed {seed}, rewriter round {round}");
        let at = rng.below(s.keys.len() as u64) as usize;
        for k in s.keys.iter().skip(at).take(600) {
            match s.model.get(k) {
                Some(v) => db.put(k, v),
                None => db.delete(k),
            }
            .unwrap_or_else(|e| panic!("{ctx}: write {}: {e}", show(k)));
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        if round % 4 == 3 {
            db.compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        }
    }
}

#[test]
fn eight_readers_with_compactions_on_a_64_page_cache_match_the_model() {
    let s = mixed_store("concurrent");
    let cache = 64 * PAGE_COST;
    for seed in g5_seeds(2) {
        for g in [1u8, 4] {
            let ctx = format!("seed {seed}, gap {g}");
            let mut o = gap_opts(cache, g);
            o.l0_compaction_trigger = 3;
            o.memtable_bytes = 4 << 20;
            let (db, _log) = s.open(o, &ctx);
            let snap = db.snapshot();
            let start = Barrier::new(READERS + 1);
            std::thread::scope(|sc| {
                for t in 0..READERS {
                    let (db, s, snap, start) = (&db, &s, &snap, &start);
                    sc.spawn(move || reader(db, s, snap, seed, t, start));
                }
                let (db, s, start) = (&db, &s, &start);
                sc.spawn(move || rewriter(db, s, seed, start));
            });
            assert!(
                db.shape().tables.iter().sum::<usize>() >= 1,
                "{ctx}: no table"
            );
            assert_charge(&db, cache, &format!("{ctx}: at quiescence"));
            g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: after the threads"));
            g3c_util::check_gets_at(
                &db,
                &snap,
                &s.model,
                &s.keys,
                &format!("{ctx}: get_at after the threads"),
            );
            assert_charge(&db, cache, &format!("{ctx}: after the last reads"));
            drop(snap);
            db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
        }
    }
}
