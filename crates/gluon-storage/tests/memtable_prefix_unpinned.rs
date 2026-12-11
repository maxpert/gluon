//! Slice 016, requirement 2 (`the design notes`)
//! and the maintainer's ruling: the memtable reads under epoch guards
//! scoped to one call. No guard outlives a read call, so the calling thread
//! is not pinned after `insert`, `get`, `iter`, `range`, or between two
//! `next` calls on an iterator (including across refills, the end of the
//! stream, and after the memtable is dropped). A guard held across calls
//! would stall epoch reclamation for every other user of the default
//! collector.

use std::sync::Arc;

use crossbeam_epoch::is_pinned;
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::memtable::Memtable;

/// More than several refills of an iterator's buffer (at most 64 each).
const N: u64 = 1000;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn loaded() -> Arc<Memtable> {
    let m = Arc::new(Memtable::new());
    for i in 0..N {
        m.insert(&key(i), i + 1, Kind::Value, b"v");
        assert!(!is_pinned(), "pinned after insert {i}");
    }
    m
}

#[test]
fn not_pinned_on_entry() {
    assert!(!is_pinned());
}

#[test]
fn get_leaves_the_thread_unpinned() {
    let m = loaded();
    for i in 0..N {
        assert!(m.get(&key(i), MAX_SEQ).is_some());
        assert!(!is_pinned(), "pinned after a hit on {i}");
        assert!(m.get(&key(i), 0).is_none());
        assert!(!is_pinned(), "pinned after a snapshot miss on {i}");
    }
    assert!(m.get(b"zzz", MAX_SEQ).is_none());
    assert!(!is_pinned(), "pinned after a miss past the end");
    assert!(m.get(b"", MAX_SEQ).is_none());
    assert!(!is_pinned(), "pinned after a miss before the start");
    let empty = Memtable::new();
    assert!(empty.get(b"k", MAX_SEQ).is_none());
    assert!(!is_pinned(), "pinned after a get on an empty memtable");
}

#[test]
fn range_leaves_the_thread_unpinned_between_next_calls() {
    let m = loaded();
    for start in [&b""[..], b"key000500", b"key000999", b"zzz"] {
        let mut r = m.range(start);
        assert!(!is_pinned(), "pinned after range({start:?})");
        for (n, item) in r.by_ref().enumerate() {
            assert!(!is_pinned(), "pinned after next #{n} of range({start:?})");
            assert_eq!(item.3, b"v");
        }
        assert!(!is_pinned(), "pinned at the end of range({start:?})");
        assert!(r.next().is_none());
        assert!(!is_pinned());
    }
}

#[test]
fn iter_leaves_the_thread_unpinned_between_next_calls() {
    let m = loaded();
    let mut it = m.iter();
    assert!(!is_pinned());
    let mut n = 0u64;
    while it.next().is_some() {
        assert!(!is_pinned(), "pinned after next #{n} of iter");
        n += 1;
    }
    assert_eq!(n, N);
    assert!(!is_pinned());
}

/// An iterator that outlives the memtable still reads under call-scoped
/// guards, and inserts interleaved with its steps pin nothing either.
#[test]
fn interleaved_inserts_and_steps_after_drop_leave_the_thread_unpinned() {
    let m = loaded();
    let mut r = m.range(b"");
    for i in 0..200 {
        assert!(r.next().is_some());
        m.insert(&key(N + i), N + i + 1, Kind::Tombstone, b"");
        assert!(!is_pinned(), "pinned after interleaved step {i}");
    }
    drop(m);
    while r.next().is_some() {
        assert!(!is_pinned(), "pinned after a step past the memtable's drop");
    }
    assert!(!is_pinned());
}

/// Each reader thread is unpinned after every call, while a writer inserts.
#[test]
fn concurrent_readers_stay_unpinned_between_calls() {
    let m = loaded();
    std::thread::scope(|s| {
        let w = Arc::clone(&m);
        s.spawn(move || {
            for i in 0..N {
                w.insert(&key(i), N + i + 1, Kind::Value, b"w");
                assert!(!is_pinned());
            }
        });
        for _ in 0..3 {
            let m = Arc::clone(&m);
            s.spawn(move || {
                for i in (0..N).step_by(7) {
                    assert!(m.get(&key(i), MAX_SEQ).is_some());
                    assert!(!is_pinned());
                    let mut r = m.range(&key(i));
                    for _ in 0..100 {
                        if r.next().is_none() {
                            break;
                        }
                        assert!(!is_pinned());
                    }
                }
            });
        }
    });
    assert!(!is_pinned());
}
