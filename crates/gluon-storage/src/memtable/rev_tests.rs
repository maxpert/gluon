//! Slice 048b, acceptance §4.5: the memtable cursor in reverse (R3),
//! `the design notes`. Written before the code;
//! the implementer must not edit them.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! MemRange::{seek_rev(key), seek_rev_before(key), seek_to_last(),
//!            prev() -> bool, skip_user_key_back() -> bool}
//! Cursor::{the same}                          (max_seq: Cursor::new(.., max_seq))
//! ```
//!
//! - `seek_rev(k)`: the next `prev` yields the last entry in internal
//!   order whose user key is `<= k`: the *oldest* version of the greatest
//!   such key (reverse internal order is user key descending, seq
//!   ascending). `seek_rev_before(k)`: the same with `< k`.
//!   `seek_to_last()`: the map's last entry.
//! - `prev()` steps one entry back; false before the first.
//! - `skip_user_key_back()` steps back past every version of the current
//!   user key, to the last entry (oldest version) of the greatest smaller
//!   user key; false before the first.
//!
//! Tests: a reverse walk across refills equals the forward walk reversed
//! (3 x `REFILL` + 5 versions of one key); the seeks at every edge
//! (empty key, `FF` keys, before all, past all, between keys); `max_seq`
//! skipping, including a refill whose last entry read is above `max_seq`;
//! a reverse skip past a key at every refill offset; strictly decreasing
//! output under inserts made between steps and under a concurrent writer.
//! Under `--cfg gluon_canary`, `MemRevInclusive` (a refill that restarts
//! at its position inclusive) must fail
//! [`reverse_walk_across_refills_equals_forward_reversed`].
//!
//! Seeds: `GLUON_MEMTABLE_REV_SEEDS` (default 8), `GLUON_MEMTABLE_REV_SEED=n`
//! replays one. A seeded failure names its seed.

use std::cmp::Ordering;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::thread;

use super::{Cursor, FIRST_REFILL, MemRange, Memtable, REFILL};
use crate::fs::SimRng;
use crate::key::{Kind, Seq, cmp_internal};

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_MEMTABLE_REV_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_MEMTABLE_REV_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(8u64);
    (0..n).collect()
}

/// The current entry of a lending range cursor, copied out.
fn cur(r: &MemRange) -> Item {
    (r.key().to_vec(), r.seq(), r.kind(), r.value().to_vec())
}

/// Every entry from a reverse position on, by `prev`.
fn rest_rev(r: &mut MemRange) -> Vec<Item> {
    let mut out = Vec::new();
    while r.prev() {
        out.push(cur(r));
    }
    out
}

/// The memtable's entries in internal order (the forward cursor).
fn forward(m: &Arc<Memtable>) -> Vec<Item> {
    m.range(b"").collect()
}

/// Keys `a` (3 versions), `b` (3 x REFILL + 5), `c` (1), `d` (2); seqs
/// ascending in insert order, values the seq's bytes.
fn runs() -> Arc<Memtable> {
    let m = Arc::new(Memtable::new());
    let mut seq = 0;
    for (k, versions) in [(&b"a"[..], 3), (b"b", 3 * REFILL + 5), (b"c", 1), (b"d", 2)] {
        for _ in 0..versions {
            seq += 1;
            m.insert(k, seq, Kind::Value, &seq.to_le_bytes());
        }
    }
    m
}

#[track_caller]
fn assert_strictly_decreasing(items: &[Item], ctx: &str) {
    for (i, w) in items.windows(2).enumerate() {
        assert_eq!(
            cmp_internal(&w[0].0, w[0].1, &w[1].0, w[1].1),
            Ordering::Greater,
            "{ctx}: entries {i} ({:?}@{}) and {} ({:?}@{}) are not strictly decreasing in \
             internal order",
            w[0].0.escape_ascii().to_string(),
            w[0].1,
            i + 1,
            w[1].0.escape_ascii().to_string(),
            w[1].1
        );
    }
}

/// A reverse walk over every refill size (8, doubling to `REFILL`) equals
/// the forward walk reversed, entry for entry, with one key holding more
/// versions than three refills; the lent accessors agree with the copy.
#[test]
pub(crate) fn reverse_walk_across_refills_equals_forward_reversed() {
    let m = runs();
    let mut want = forward(&m);
    assert_eq!(want.len(), 3 + 3 * REFILL + 5 + 1 + 2, "test bug");
    want.reverse();
    let mut r = m.range(b"");
    r.seek_to_last();
    let got = rest_rev(&mut r);
    assert_strictly_decreasing(&got, "seek_to_last, then prev to the start");
    assert_eq!(got.len(), want.len(), "reverse walk length");
    assert!(
        got == want,
        "the reverse walk is not the forward walk reversed"
    );
    // Before the first: prev stays false.
    assert!(!r.prev(), "prev before the first entry");
    // A second walk on the same cursor (its buffers reused) is the same.
    r.seek_to_last();
    assert!(rest_rev(&mut r) == want, "a second reverse walk differs");
    // From a forward position, a reverse seek turns the cursor around.
    r.seek(b"b");
    assert!(r.advance());
    r.seek_to_last();
    assert!(
        rest_rev(&mut r) == want,
        "a reverse walk after a forward step differs"
    );
}

/// `seek_rev(k)` reaches the last entry with user key `<= k` (the oldest
/// version of the greatest such key), `seek_rev_before(k)` with `< k`:
/// present keys, keys between, before all, past all, the empty key and
/// `FF` keys, each then walked to the start.
#[test]
fn reverse_seeks_land_on_the_last_entry_at_or_below_the_key() {
    let m = Arc::new(Memtable::new());
    let keys: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x00],
        b"a".to_vec(),
        b"b".to_vec(),
        b"b\x00".to_vec(),
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 24],
    ];
    let mut seq = 0;
    for k in &keys {
        for _ in 0..3 {
            seq += 1;
            m.insert(k, seq, Kind::Value, &seq.to_le_bytes());
        }
    }
    let all = forward(&m);
    let mut probes = keys.clone();
    probes.extend([
        b"a\x00".to_vec(),
        b"ab".to_vec(),
        b"c".to_vec(),
        vec![0xFE],
        vec![0xFF; 9],
        vec![0xFF; 25],
        vec![0xFF; 1024],
    ]);
    for k in &probes {
        for strict in [false, true] {
            let want: Vec<Item> = all
                .iter()
                .filter(|e| if strict { e.0 < *k } else { e.0 <= *k })
                .rev()
                .cloned()
                .collect();
            let mut r = m.range(b"");
            if strict {
                r.seek_rev_before(k);
            } else {
                r.seek_rev(k);
            }
            let got = rest_rev(&mut r);
            let ctx = format!(
                "{} {:?}",
                if strict {
                    "seek_rev_before"
                } else {
                    "seek_rev"
                },
                k.escape_ascii().to_string()
            );
            assert!(
                got == want,
                "{ctx}: got {} entries, want {}; first got {:?}, want {:?}",
                got.len(),
                want.len(),
                got.first().map(|e| (e.0.escape_ascii().to_string(), e.1)),
                want.first().map(|e| (e.0.escape_ascii().to_string(), e.1))
            );
        }
    }
    // An empty memtable: nothing in either seek.
    let e = Arc::new(Memtable::new());
    let mut r = e.range(b"");
    r.seek_to_last();
    assert!(!r.prev(), "an empty memtable has no last entry");
    r.seek_rev(&[0xFF; 8]);
    assert!(!r.prev());
}

/// `max_seq` filtering in reverse: only entries at or below it, in
/// strictly decreasing order, equal to the forward cursor's at the same
/// `max_seq` reversed; including a refill whose last entry read is above
/// `max_seq` (its position is then on an entry it did not buffer), and
/// a reverse skip from there.
#[test]
fn reverse_max_seq_skips_newer_entries() {
    let m = Memtable::new();
    // From `seek_rev(b"c")`, the first reverse refill (FIRST_REFILL
    // entries) reads `c`'s FIRST_REFILL - 1 visible versions and ends on
    // `bz`'s hidden one, which it does not buffer: its position is then a
    // key other than the current one.
    let c_versions = FIRST_REFILL as u64 - 1;
    m.insert(b"a", 40, Kind::Value, b"a");
    m.insert(b"b", 1001, Kind::Value, b"hidden");
    m.insert(b"b", 50, Kind::Value, b"b");
    m.insert(b"bz", 1000, Kind::Value, b"hidden");
    for seq in 1..=c_versions {
        m.insert(b"c", seq, Kind::Value, b"c");
    }
    for seq in 0..3 * REFILL as u64 {
        m.insert(b"d", 2000 + seq, Kind::Value, b"d-hidden");
    }
    let max_seq = 100;
    let mut fwd = Cursor::new(Arc::clone(&m.map), b"", max_seq);
    let mut want = Vec::new();
    while let Some(e) = fwd.next() {
        want.push(e);
    }
    assert!(want.iter().all(|e| e.1 <= max_seq), "test bug");
    want.reverse();
    let mut c = Cursor::new(Arc::clone(&m.map), b"", max_seq);
    c.seek_to_last();
    let mut got = Vec::new();
    while c.prev() {
        let s = *c.slot().expect("a current entry after prev");
        got.push((c.cur_key().to_vec(), s.seq, s.kind, c.cur_value().to_vec()));
    }
    assert_strictly_decreasing(&got, "max_seq reverse walk");
    assert!(
        got == want,
        "reverse at max_seq {max_seq}: got {:?}, want {:?}",
        got.iter().map(|e| (e.0.clone(), e.1)).collect::<Vec<_>>(),
        want.iter().map(|e| (e.0.clone(), e.1)).collect::<Vec<_>>()
    );
    // A reverse skip from `c` lands on `b`'s visible version, not past it.
    let mut c = Cursor::new(Arc::clone(&m.map), b"", max_seq);
    c.seek_rev(b"c");
    assert!(c.prev());
    assert_eq!((c.cur_key(), c.slot().unwrap().seq), (&b"c"[..], 1));
    assert!(c.skip_user_key_back());
    assert_eq!(
        (c.cur_key(), c.slot().unwrap().seq, c.cur_value()),
        (&b"b"[..], 50, &b"b"[..])
    );
    assert!(c.skip_user_key_back());
    assert_eq!(c.cur_key(), b"a");
    assert!(!c.skip_user_key_back());
}

/// A reverse skip from anywhere in a key's run of versions lands on the
/// oldest version of the next smaller key, whatever the refill offset;
/// and from the first key it is false.
#[test]
fn reverse_skip_past_a_key_at_every_refill_offset() {
    let m = runs();
    let all = forward(&m);
    let oldest = |k: &[u8]| {
        all.iter()
            .rev()
            .find(|e| e.0 == k)
            .cloned()
            .expect("test bug: key present")
    };
    let b_versions = 3 * REFILL + 5;
    let mut r = m.range(b"");
    for steps in 0..b_versions {
        r.seek_rev(b"b");
        for _ in 0..=steps {
            assert!(r.prev(), "{steps} steps into b");
        }
        assert_eq!(r.key(), b"b", "after {} steps", steps + 1);
        assert!(r.skip_user_key_back(), "skip from b after {steps} steps");
        assert!(
            cur(&r) == oldest(b"a"),
            "skip from b after {} steps: got {:?}@{}, want a's oldest",
            steps + 1,
            r.key().escape_ascii().to_string(),
            r.seq()
        );
        // And the walk goes on through a's versions, then ends.
        let rest = rest_rev(&mut r);
        assert_eq!(rest.len(), 2, "a's two newer versions after the skip");
        assert!(!r.prev());
    }
    // From the last key over every refill size, key by key.
    r.seek_to_last();
    let mut firsts = Vec::new();
    let mut more = r.prev();
    while more {
        firsts.push(cur(&r));
        more = r.skip_user_key_back();
    }
    let want: Vec<Item> = [&b"d"[..], b"c", b"b", b"a"]
        .iter()
        .map(|k| oldest(k))
        .collect();
    assert!(
        firsts == want,
        "key by key in reverse: {:?}",
        firsts
            .iter()
            .map(|e| (e.0.clone(), e.1))
            .collect::<Vec<_>>()
    );
    // From no current entry a reverse skip is a plain step back.
    r.seek_to_last();
    assert!(r.skip_user_key_back());
    assert!(cur(&r) == oldest(b"d"));
}

/// Inserts made between reverse steps (keys before, inside and after the
/// position; newer versions of keys already passed and not yet reached)
/// never break the order: the output stays strictly decreasing, and every
/// entry present before the walk began is yielded exactly once.
#[test]
fn reverse_output_is_strictly_decreasing_under_inserts_between_steps() {
    for seed in seeds() {
        let r = catch_unwind(AssertUnwindSafe(|| interleaved_inserts(seed)));
        if let Err(p) = r {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            panic!("seed {seed} (replay with GLUON_MEMTABLE_REV_SEED={seed}): {msg}");
        }
    }
}

fn interleaved_inserts(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x048B_3E3E);
    let m = Arc::new(Memtable::new());
    let key = |i: u64| format!("k{i:05}").into_bytes();
    let n = 6 * REFILL as u64;
    let mut seq = 0;
    for i in 0..n {
        for _ in 0..1 + rng.below(3) {
            seq += 1;
            m.insert(&key(2 * i), seq, Kind::Value, &seq.to_le_bytes());
        }
    }
    let before = forward(&m);
    let mut r = m.range(b"");
    r.seek_to_last();
    let mut got = Vec::new();
    while r.prev() {
        got.push(cur(&r));
        for _ in 0..rng.below(4) {
            let k = key(rng.below(2 * n + 4));
            seq += 1;
            m.insert(&k, seq, Kind::Value, b"late");
        }
    }
    assert_strictly_decreasing(&got, &format!("seed {seed}"));
    for e in &before {
        let hits = got.iter().filter(|g| g.0 == e.0 && g.1 == e.1).count();
        assert_eq!(
            hits,
            1,
            "seed {seed}: {:?}@{} present before the walk, yielded {hits} times",
            e.0.escape_ascii().to_string(),
            e.1
        );
    }
}

/// A writer thread inserting while a reader walks in reverse: the reader's
/// output is strictly decreasing in internal order, walk after walk.
#[test]
fn reverse_output_is_strictly_decreasing_under_a_concurrent_writer() {
    let m = Arc::new(Memtable::new());
    let key = |i: u64| format!("w{:06}", i * 7919 % 4096).into_bytes();
    for s in 1..=2000u64 {
        m.insert(&key(s), s, Kind::Value, b"base");
    }
    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (m, stop) = (Arc::clone(&m), Arc::clone(&stop));
        thread::spawn(move || {
            let mut s = 2000u64;
            while !stop.load(AtomicOrdering::Relaxed) && s < 400_000 {
                s += 1;
                m.insert(&key(s), s, Kind::Value, b"late");
            }
        })
    };
    let mut r = m.range(b"");
    for walk in 0..20 {
        r.seek_to_last();
        let got = rest_rev(&mut r);
        assert!(got.len() >= 2000, "walk {walk}: {} entries", got.len());
        assert_strictly_decreasing(&got, &format!("walk {walk} under a concurrent writer"));
    }
    stop.store(true, AtomicOrdering::Relaxed);
    writer.join().unwrap();
}

/// Canary (`--cfg gluon_canary`): `MemRevInclusive` must fail
/// [`reverse_walk_across_refills_equals_forward_reversed`] (a duplicate
/// entry at each refill boundary).
#[cfg(gluon_canary)]
#[test]
fn canary_mem_rev_inclusive() {
    use crate::page::canary::{self, Canary};
    canary::plant(None);
    reverse_walk_across_refills_equals_forward_reversed();
    canary::plant(Some(Canary::MemRevInclusive));
    let r = catch_unwind(reverse_walk_across_refills_equals_forward_reversed);
    canary::plant(None);
    assert!(
        r.is_err(),
        "MemRevInclusive: reverse_walk_across_refills_equals_forward_reversed passed with the bug \
         planted"
    );
}
