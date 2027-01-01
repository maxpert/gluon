//! Gets that read and unpack at once never wait for each other's buffers.
//!
//! The store is `tests/cc_util`'s packed store without a block cache, so every get
//! reads pages into the store's buffers and unpacks from them. 8 reader threads start
//! together at a barrier and each runs `ROUNDS` rounds of a get of a value of 70,000 B
//! cut into pieces, a get of a value that is packed with the dictionary and lies behind
//! its frame, a get of a small packed value and a `multi_get` of the three, every
//! answer checked against the model. Then, per reader (`table_cache::scratch_locks`,
//! this thread's counts):
//!
//! - it took the scratch (the path ran);
//! - **no blocking acquisition** of a lock on the readers' free scratch
//!   (`waits` = 0): a reader never waits for another to take or give one;
//! - **no busy try** of its own shard (`busy` = 0): with 8 readers (at
//!   most 16, the shard count), no two readers share a shard's lock.
//!
//! And the charge: after the readers, the metadata share holds at most 8
//! readers' scratch (2 × 64 KiB each) above its
//! level before them; the scratch stays charged while the store keeps it,
//! and `Db::empty_table_cache` lets go of every free scratch, of every
//! shard (the share falls by at least the main thread's own, and a second
//! call changes nothing).
//!
//! This binary holds one test, so no other test's threads touch the
//! process-wide thread numbering the shards are picked by.
//!
//! Run: `cargo test -p gluon-storage --release --test opt1b_scratch`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::sync::Barrier;

use gluon_storage::Db;
use gluon_storage::table_cache::{ScratchLocks, scratch_locks};

use cc_util::*;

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
    let fx = packed_store();
    let mut o = fx.opts.clone();
    o.block_cache_bytes = 0;
    let db = fx.open(&o);
    let long = |k: &&Vec<u8>| fx.model[*k].len() == 9_000;
    let end = fx.packed.iter().find(long).expect("a packed end value");
    let small = fx.packed.iter().find(|k| !long(k)).expect("a small one");
    let keys = [&key(LARGE_AT)[..], end, small];
    // The table and its dictionary loaded, and the main thread's own scratch made.
    for _ in 0..2 {
        for k in keys {
            fx.check(&db, k, "warm");
        }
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
                        for k in keys {
                            fx.check(&db, k, "a reader");
                        }
                        let got = db.multi_get(&keys).expect("multi_get");
                        let want = keys.map(|k| fx.model.get(k).cloned());
                        assert!(got == want, "multi_get: a wrong value");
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
        "opt1b_scratch report: per reader {counts:?}; metadata share +{} B",
        after as i64 - base as i64
    );
    for (r, c) in counts.iter().enumerate() {
        assert!(
            c.takes >= (ROUNDS * 4) as u64,
            "reader {r} took no buffers for some reads ({c:?})"
        );
        assert!(
            c.waits == 0 && c.busy == 0,
            "reader {r}: {c:?}: want no blocking acquisition of a lock on the readers' free \
             scratch and no busy try of its own shard"
        );
    }
    let bound = READERS as u64 * 2 * 65_536;
    assert!(
        after <= base + bound,
        "the metadata share grew {} B over 8 readers: want at most 8 readers' scratch \
         ({bound} B)",
        after as i64 - base as i64
    );
    db.empty_table_cache();
    let released = metadata(&db);
    // A scratch keeps at least the pages of the last read.
    assert!(
        released + 4_096 <= base,
        "after empty_table_cache the metadata share is {released} B, before the readers {base} \
         B: want every free scratch let go (at least the main thread's)"
    );
    db.empty_table_cache();
    assert_eq!(
        metadata(&db),
        released,
        "a second empty_table_cache found more to let go"
    );
    db.close().expect("close");
}
