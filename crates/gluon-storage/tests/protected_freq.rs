//! Slice 062 review round 1 (coverage gap): **the `Protected` class
//! demotes by frequency, not by FIFO order.** When a `Protected` insert
//! overflows the share, the oldest protected entry *not hit* is demoted to
//! `Normal` (`BlockCache::insert_with`'s doc): a head whose frequency is
//! above 0 has it lowered by 1 and goes to the tail (a second chance).
//!
//! The mutation this pins (nothing else caught it alone): `victim()`
//! ignoring frequency for the protected list only, so the head is demoted
//! even when it was hit. `s3fifo_policy.rs` and `s3fifo_replay.rs` catch
//! the same mutation on the `Main` list.
//!
//! One shard, capacity 8C, key-page share 50 (protected cap 4C), entries
//! of charge C, each on its own file so `file_usage` tells protected from
//! demoted. Deterministic; no seeds.

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, Priority, S3Queue};

const C: u64 = 1_000;

fn len() -> u64 {
    C - ENTRY_OVERHEAD
}

/// Whether file `f`'s one entry is held and protected, held and demoted
/// (on main), or gone.
#[derive(Debug, PartialEq, Eq)]
enum State {
    Protected,
    Demoted,
    Gone,
}

fn state(c: &BlockCache<u64>, f: u64) -> State {
    match c.file_usage(f) {
        (1, p) if p == C => {
            assert_eq!(
                c.s3fifo_place(f, 0),
                None,
                "file {f}: protected but on S3-FIFO"
            );
            State::Protected
        }
        (1, 0) => {
            assert!(
                matches!(c.s3fifo_place(f, 0), Some((S3Queue::Main, _))),
                "file {f}: demoted, but not on main: {:?}",
                c.s3fifo_place(f, 0)
            );
            State::Demoted
        }
        (0, 0) => State::Gone,
        other => panic!("file {f}: test bug: file_usage {other:?}"),
    }
}

fn insert(c: &BlockCache<u64>, f: u64) {
    c.insert_with(f, 0, Arc::new(f), len(), Priority::Protected);
}

/// Files 1..=4 fill the protected cap; file 1 is hit once (frequency 1),
/// file 2 not. Inserting file 5 must demote file 2, the oldest not hit,
/// and keep file 1 protected with its frequency spent (it then goes when
/// its turn at the head comes round again, files 3 and 4 before it).
#[test]
fn a_hit_protected_entry_gets_a_second_chance_before_demotion() {
    let c: BlockCache<u64> = BlockCache::with_key_page_share(8 * C, 1, 50);
    assert_eq!(c.shards(), 1, "test bug: shards");
    for f in 1..=4 {
        insert(&c, f);
    }
    assert_eq!(
        c.protected_usage(),
        4 * C,
        "test bug: the four entries are not all protected"
    );
    assert_eq!(
        c.get(1, 0).as_deref(),
        Some(&1),
        "test bug: file 1 not held"
    );

    // Order 1(f1) 2 3 4: file 1 gets a second chance (to the tail, f0);
    // file 2 is demoted.
    insert(&c, 5);
    assert_eq!(
        state(&c, 1),
        State::Protected,
        "the hit protected head was demoted: the protected class ignores frequency"
    );
    assert_eq!(
        state(&c, 2),
        State::Demoted,
        "the oldest protected entry not hit was not the one demoted"
    );
    assert_eq!(
        c.s3fifo_place(2, 0),
        Some((S3Queue::Main, 0)),
        "a demoted entry enters main at frequency 0"
    );
    assert_eq!(c.protected_usage(), 4 * C);

    // Order 3 4 1(f0) 5: files 3 and 4 go next, then file 1, its frequency
    // spent by the second chance.
    insert(&c, 6);
    insert(&c, 7);
    assert_eq!(state(&c, 3), State::Demoted, "after file 6");
    assert_eq!(state(&c, 4), State::Demoted, "after file 7");
    assert_eq!(state(&c, 1), State::Protected, "after file 7");
    insert(&c, 8);
    assert_eq!(
        state(&c, 1),
        State::Demoted,
        "the second chance did not spend file 1's frequency"
    );
    for f in 5..=8 {
        assert_eq!(state(&c, f), State::Protected, "file {f} at the end");
    }
    assert_eq!(c.protected_usage(), 4 * C);
    assert_eq!(c.usage(), 8 * C, "nothing should have been evicted");
    assert_eq!(c.entries(), 8);
}
