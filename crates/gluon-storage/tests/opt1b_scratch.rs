//! Slice OPT1b (follow-up of OPT1, measured: at 8 readers the packed gets
//! of `opt1_read_scaling` waited on the store's one lock around the free
//! codec scratch, `take_scratch` and `give_scratch`): concurrent packed
//! gets never wait on a scratch lock another reader holds.
//!
//! Each fixture is `tests/cc_util`'s packed store with the edge values of
//! `tests/cd_util` (key `EDGE_MAX`: 65,536 B stored in 65,535 B, kind 5,
//! crossing pages, so each get of it gathers into the reader's 64 KiB
//! scratch), runs and ILV, with and without a dictionary (without one,
//! every packed get also borrows the scratch's slot-0 decoder). 8 reader
//! threads start together at a barrier and each runs `ROUNDS` rounds of a
//! get of the cross-page value, a get of a kind 2 value and a `multi_get`
//! of both, every answer checked against the model. Then, per reader
//! (`table_cache::scratch_locks`, this thread's counts):
//!
//! - it took the scratch (the path ran);
//! - **no blocking acquisition** of a lock on the readers' free scratch
//!   (`waits` = 0): a reader never waits for another to take or give one;
//! - **no busy try** of its own shard (`busy` = 0): with 8 readers (at
//!   most 16, the shard count), no two readers share a shard's lock.
//!
//! And the charge (design 06 §5.5, "64 KiB per reader", rule 8): after the
//! readers, the metadata share holds at most 8 readers' scratch (2 ×
//! 64 KiB each, as `cc_pool`'s bound) above its level before them; the
//! scratch stays charged while the store keeps it, and
//! `Db::empty_table_cache` lets go of every free scratch, of every shard
//! (the share falls by at least the main thread's own, and a second call
//! changes nothing).
//!
//! This binary holds one test, so no other test's threads touch the
//! process-wide thread numbering the shards are picked by.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test opt1b_scratch`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use std::sync::Barrier;

use gluon_storage::Db;
use gluon_storage::db::ValueLayout;
use gluon_storage::table_cache::{ScratchLocks, scratch_locks};

use cc_util::*;
use cd_util::*;

const READERS: usize = 8;
const ROUNDS: usize = 64;

fn metadata(db: &Db) -> u64 {
    db.memory_usage().metadata.live
}

fn delta(a: ScratchLocks, b: ScratchLocks) -> ScratchLocks {
    ScratchLocks {
        takes: b.takes - a.takes,
        waits: b.waits - a.waits,
        busy: b.busy - a.busy,
    }
}

#[test]
fn concurrent_packed_gets_never_wait_on_a_scratch_lock() {
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            let spec = edge_spec(Spec::new(Shape::L1, layout, dict));
            let fx = packed_store(&spec);
            let what = fx.what();
            let big = key(EDGE_MAX);
            let e = fx
                .ents
                .iter()
                .find(|e| e.key == big)
                .expect("fixture: the big entry")
                .clone();
            assert!(
                e.is_kind5() && crosses_pages(&fx, &e),
                "{what}: fixture: the 65,535 B stored value is kind 5 and crosses pages"
            );
            let k2 = fx.nth_packed(fx.first_kind2()).key.clone();
            let (want_big, want_k2) = (fx.model[&big].clone(), fx.model[&k2].clone());
            let db = fx.open_ok();
            // Warm: the table, its dictionary and every page cached, and
            // the main thread's own scratch made.
            for _ in 0..2 {
                check_get(&db, &big, want_big.as_ref(), false, &what);
                check_get(&db, &k2, want_k2.as_ref(), false, &what);
            }
            let base = metadata(&db);
            let gate = Barrier::new(READERS);
            let counts: Vec<ScratchLocks> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..READERS)
                    .map(|_| {
                        s.spawn(|| {
                            let before = scratch_locks();
                            gate.wait();
                            for _ in 0..ROUNDS {
                                check_get(&db, &big, want_big.as_ref(), false, &what);
                                check_get(&db, &k2, want_k2.as_ref(), false, &what);
                                let got = db
                                    .multi_get(&[&big, &k2])
                                    .unwrap_or_else(|e| panic!("{what}: multi_get: {e}"));
                                assert!(
                                    got == vec![want_big.clone(), want_k2.clone()],
                                    "{what}: multi_get: a wrong value"
                                );
                            }
                            delta(before, scratch_locks())
                        })
                    })
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().expect("reader thread"))
                    .collect()
            });
            let after = metadata(&db);
            println!(
                "opt1b_scratch report: {what}: per reader {counts:?}; metadata share +{} B",
                after as i64 - base as i64
            );
            for (r, c) in counts.iter().enumerate() {
                assert!(
                    c.takes > 0,
                    "{what}: reader {r} took no codec scratch ({c:?}): the path did not run"
                );
                assert!(
                    c.waits == 0 && c.busy == 0,
                    "{what}: reader {r}: {c:?}: want no blocking acquisition of a lock on the \
                     readers' free scratch and no busy try of its own shard"
                );
            }
            let bound = READERS as u64 * 2 * 65_536;
            assert!(
                after <= base + bound,
                "{what}: the metadata share grew {} B over 8 readers: want at most 8 readers' \
                 scratch ({bound} B)",
                after as i64 - base as i64
            );
            db.empty_table_cache();
            let released = metadata(&db);
            assert!(
                released + 65_535 <= base,
                "{what}: after empty_table_cache the metadata share is {released} B, before the \
                 readers {base} B: want every free scratch let go (at least the main thread's)"
            );
            db.empty_table_cache();
            assert_eq!(
                metadata(&db),
                released,
                "{what}: a second empty_table_cache found more to let go"
            );
            db.close().expect("close");
        }
    }
}
