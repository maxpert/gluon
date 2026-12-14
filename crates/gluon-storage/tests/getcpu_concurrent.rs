//! Slice 045, acceptance 5 (**frames are never shared wrongly**): 8
//! getter threads and 2 long scanners on a 16-page cache, with background
//! compaction: every `get` and every scan row equals the model, and the
//! charge equals the resident pages at quiescence.
//!
//! The store is `g5_util::engine::mixed_store` (one L0 table: inline
//! groups, groups with short runs read whole, long runs, empty values,
//! tombstones), opened with `Background::Threads` (flushes and
//! compactions on the store's own workers, beside the readers) at gap 1
//! and 4. Eight getter threads run seeded mixes of `get` (present and
//! absent keys) and `get_at` at a snapshot taken before the threads
//! start; two scanner threads run long scans (100 to 2,000 rows, and a
//! full scan); an eleventh thread rewrites chunks of the store with the
//! same answers and flushes, so the workers compact and tables (and their
//! pages) leave the cache while the readers run. The model never changes.
//! On a 16-page cache nearly every read evicts, so frames go back and
//! forth between the cache and the threads' spares the whole time; a
//! frame reused while a reader still held it would show as a wrong value
//! or a wrong row. The threads start at a barrier; nothing sleeps.
//!
//! At quiescence (every thread joined, then `Db::compact`, which returns
//! when no compaction is due): `g4_util::assert_charge`, every key read
//! once more, and the invariant again.
//!
//! `GLUON_GETCPU_SEEDS` (default 2) sets the seeds, `GLUON_GETCPU_SEED`
//! replays one; the seed and the thread are in every failure message.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use std::sync::{Arc, Barrier};

use gluon_storage::db::Background;
use gluon_storage::{Db, Snapshot};

use g4_util::{PAGE_COST, Rng, Store, absent, assert_charge};
use g5_util::engine::*;
use g5_util::show;

const GETTERS: usize = 8;
const SCANNERS: usize = 2;
const GETS: usize = 5_000;
const SCANS: usize = 12;

fn getter(db: &Db, s: &Store, snap: &Snapshot, seed: u64, t: usize, start: &Barrier) {
    let mut rng = Rng::new(seed * 1_000 + t as u64);
    let n = s.keys.len() as u64;
    start.wait();
    for op in 0..GETS {
        let ctx = format!("seed {seed}, getter {t}, op {op}");
        let k = s.keys[rng.below(n) as usize].clone();
        if rng.below(3) == 0 {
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
        } else {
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
    }
}

fn scanner(db: &Db, s: &Store, snap: &Snapshot, seed: u64, t: usize, start: &Barrier) {
    let mut rng = Rng::new(seed * 7_919 + t as u64 + 100);
    let n = s.keys.len() as u64;
    start.wait();
    for op in 0..SCANS {
        let ctx = format!("seed {seed}, scanner {t}, scan {op}");
        let (from, limit) = if op == 0 {
            (Vec::new(), usize::MAX)
        } else {
            (
                s.keys[rng.below(n) as usize].clone(),
                100 + rng.below(1_900) as usize,
            )
        };
        let at_snap = op % 2 == 1;
        let got = if at_snap {
            db.scan_at(snap, &from, None, limit)
        } else {
            db.scan(&from, None, limit)
        }
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let want = g3c_util::model_scan(&s.model, &from, None, limit);
        if got != want {
            let at = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "{ctx}: scan{} from {} limit {limit}: {} rows, want {}; first difference at \
                 row {at} ({:?} against {:?})",
                if at_snap { "_at" } else { "" },
                show(&from),
                got.len(),
                want.len(),
                got.get(at).map(|r| (show(&r.0), r.1.len())),
                want.get(at).map(|r| (show(&r.0), r.1.len()))
            );
        }
    }
}

/// Rewrites chunks of the store with the same answers and flushes; the
/// store's workers flush and compact.
fn rewriter(db: &Db, s: &Store, seed: u64, start: &Barrier) {
    let mut rng = Rng::new(seed ^ 0x0045_C0FF);
    start.wait();
    for round in 0..8u64 {
        let ctx = format!("seed {seed}, rewriter round {round}");
        let at = rng.below(s.keys.len() as u64) as usize;
        for k in s.keys.iter().skip(at).take(500) {
            match s.model.get(k) {
                Some(v) => db.put(k, v),
                None => db.delete(k),
            }
            .unwrap_or_else(|e| panic!("{ctx}: write {}: {e}", show(k)));
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    }
}

#[test]
fn eight_getters_and_two_scanners_with_background_compaction_on_a_16_page_cache() {
    let s = Arc::new(mixed_store("getcpu concurrent"));
    let cache = 16 * PAGE_COST;
    for seed in getcpu_util::seeds(2) {
        for g in [1u8, 4] {
            let ctx = format!("seed {seed}, gap {g}");
            let mut o = gap_opts(cache, g);
            o.background = Background::Threads;
            o.l0_compaction_trigger = 3;
            o.memtable_bytes = 4 << 20;
            let db = Db::open(Arc::new(s.sim.clone()), g3c_util::dir(), o)
                .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            let snap = db.snapshot();
            let start = Barrier::new(GETTERS + SCANNERS + 1);
            std::thread::scope(|sc| {
                for t in 0..GETTERS {
                    let (db, s, snap, start) = (&db, &*s, &snap, &start);
                    sc.spawn(move || getter(db, s, snap, seed, t, start));
                }
                for t in 0..SCANNERS {
                    let (db, s, snap, start) = (&db, &*s, &snap, &start);
                    sc.spawn(move || scanner(db, s, snap, seed, t, start));
                }
                let (db, s, start) = (&db, &*s, &start);
                sc.spawn(move || rewriter(db, s, seed, start));
            });
            db.compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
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
