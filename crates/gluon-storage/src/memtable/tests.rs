//! Slice 003 tests for the memtable (`the design notes`,
//! interface in `the design notes` §P2).
//!
//! These are written before the code and the implementer must not edit them.
//!
//! Seeds: `GLUON_MEMTABLE_SEEDS` sets the count of the differential test
//! (default 64), and `GLUON_MEMTABLE_SEED=n` replays one seed. A seeded
//! failure names its seed.
//!
//! The memtable has no persisted format and does no I/O, so there are no
//! golden-bytes, corruption or crash tests here.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::thread;

use super::{MemIter, Memtable};
use crate::batch::{BatchIter, WriteBatch};
use crate::fs::SimRng;
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq, cmp_internal};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

fn item(key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Item {
    (key.to_vec(), seq, kind, value.to_vec())
}

fn put(m: &Memtable, key: &[u8], seq: Seq, value: &[u8]) {
    m.insert(key, seq, Kind::Value, value);
}

fn del(m: &Memtable, key: &[u8], seq: Seq) {
    m.insert(key, seq, Kind::Tombstone, b"");
}

fn collect(m: &Memtable) -> Vec<Item> {
    m.iter().collect()
}

/// Sorts items into internal order: key ascending, seq descending.
fn sort_internal(items: &mut [Item]) {
    items.sort_by(|a, b| cmp_internal(&a.0, a.1, &b.0, b.1));
}

/// Every adjacent pair is strictly increasing in internal order.
fn assert_internal_order(items: &[Item], ctx: &str) {
    for (i, w) in items.windows(2).enumerate() {
        assert_eq!(
            cmp_internal(&w[0].0, w[0].1, &w[1].0, w[1].1),
            Ordering::Less,
            "{ctx}: iter entries {i} and {} are out of internal order: ({:?}, {}) then ({:?}, {})",
            i + 1,
            w[0].0,
            w[0].1,
            w[1].0,
            w[1].1
        );
    }
}

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_MEMTABLE_SEED") {
        return vec![s.trim().parse().expect("GLUON_MEMTABLE_SEED must be a u64")];
    }
    let n: u64 = env::var("GLUON_MEMTABLE_SEEDS")
        .map(|s| {
            s.trim()
                .parse()
                .expect("GLUON_MEMTABLE_SEEDS must be a u64")
        })
        .unwrap_or(64);
    (0..n).collect()
}

/// Runs `f` for each seed; a failure is re-raised naming the seed.
fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "non-string panic".to_string());
            panic!("{test}: seed {seed} failed (replay with GLUON_MEMTABLE_SEED={seed}): {msg}");
        }
    }
}

// Compile-time interface checks: the memtable is shared across threads, and
// `iter` returns an owned iterator (no borrow of the memtable).
#[allow(dead_code)]
fn assert_send_sync<T: Send + Sync>() {}
#[allow(dead_code)]
fn assert_send<T: Send + 'static>() {}
#[allow(dead_code)]
fn interface_bounds() {
    assert_send_sync::<Memtable>();
    assert_send::<MemIter>();
}

// ---------------------------------------------------------------------------
// Unit tests: empty memtable, single entries, snapshot boundaries
// ---------------------------------------------------------------------------

#[test]
fn new_memtable_is_empty() {
    let m = Memtable::new();
    assert!(m.is_empty());
    assert_eq!(collect(&m), Vec::<Item>::new());
    assert_eq!(m.get(b"", MAX_SEQ), None);
    assert_eq!(m.get(b"a", MAX_SEQ), None);
    assert_eq!(m.get(&[0xFF; 8], MAX_SEQ), None);
    assert_eq!(m.get(b"a", 0), None);
}

/// Ambiguity: §P2 doesn't say what `max_seq` returns before any insert.
/// Seq 0 is reserved as "before every write" (`key.rs`), so 0 is the only
/// value that cannot be confused with an inserted seq. Strike this test if
/// the maintainer rules otherwise.
#[test]
fn max_seq_of_empty_memtable_is_zero() {
    let m = Memtable::new();
    assert_eq!(m.max_seq(), 0);
}

#[test]
fn single_put_is_visible_at_and_above_its_seq_only() {
    let m = Memtable::new();
    put(&m, b"k", 7, b"v");
    assert!(!m.is_empty());
    assert_eq!(m.max_seq(), 7);
    assert_eq!(m.get(b"k", 7), Some((7, Kind::Value, b"v".to_vec())));
    assert_eq!(m.get(b"k", 8), Some((7, Kind::Value, b"v".to_vec())));
    assert_eq!(m.get(b"k", MAX_SEQ), Some((7, Kind::Value, b"v".to_vec())));
    assert_eq!(m.get(b"k", 6), None);
    assert_eq!(m.get(b"k", 1), None);
    assert_eq!(m.get(b"k", 0), None);
    assert_eq!(m.get(b"j", MAX_SEQ), None);
    assert_eq!(m.get(b"l", MAX_SEQ), None);
    assert_eq!(collect(&m), vec![item(b"k", 7, Kind::Value, b"v")]);
}

#[test]
fn a_single_tombstone_makes_the_memtable_non_empty() {
    let m = Memtable::new();
    del(&m, b"gone", 3);
    assert!(!m.is_empty());
    assert_eq!(m.max_seq(), 3);
    assert_eq!(m.get(b"gone", MAX_SEQ), Some((3, Kind::Tombstone, vec![])));
    assert_eq!(collect(&m), vec![item(b"gone", 3, Kind::Tombstone, b"")]);
}

#[test]
fn get_returns_newest_version_at_or_below_snapshot() {
    let m = Memtable::new();
    put(&m, b"k", 5, b"five");
    put(&m, b"k", 10, b"ten");
    put(&m, b"k", 15, b"fifteen");
    for snap in 0..=20u64 {
        let want = match snap {
            0..=4 => None,
            5..=9 => Some((5, Kind::Value, b"five".to_vec())),
            10..=14 => Some((10, Kind::Value, b"ten".to_vec())),
            _ => Some((15, Kind::Value, b"fifteen".to_vec())),
        };
        assert_eq!(m.get(b"k", snap), want, "snapshot {snap}");
    }
    assert_eq!(
        m.get(b"k", MAX_SEQ),
        Some((15, Kind::Value, b"fifteen".to_vec()))
    );
    assert_eq!(m.max_seq(), 15);
}

#[test]
fn versions_inserted_out_of_seq_order_still_resolve_by_seq() {
    let m = Memtable::new();
    put(&m, b"k", 15, b"fifteen");
    put(&m, b"k", 5, b"five");
    put(&m, b"k", 10, b"ten");
    assert_eq!(m.get(b"k", 9), Some((5, Kind::Value, b"five".to_vec())));
    assert_eq!(m.get(b"k", 12), Some((10, Kind::Value, b"ten".to_vec())));
    assert_eq!(
        m.get(b"k", MAX_SEQ),
        Some((15, Kind::Value, b"fifteen".to_vec()))
    );
    assert_eq!(m.max_seq(), 15);
    assert_eq!(
        collect(&m),
        vec![
            item(b"k", 15, Kind::Value, b"fifteen"),
            item(b"k", 10, Kind::Value, b"ten"),
            item(b"k", 5, Kind::Value, b"five"),
        ]
    );
}

// ---------------------------------------------------------------------------
// Acceptance 2: tombstones are returned, not hidden
// ---------------------------------------------------------------------------

#[test]
fn tombstones_are_returned_by_get_and_iter() {
    let m = Memtable::new();
    put(&m, b"k", 1, b"one");
    del(&m, b"k", 2);
    put(&m, b"k", 3, b"three");
    del(&m, b"k", 4);

    assert_eq!(m.get(b"k", 1), Some((1, Kind::Value, b"one".to_vec())));
    assert_eq!(m.get(b"k", 2), Some((2, Kind::Tombstone, vec![])));
    assert_eq!(m.get(b"k", 3), Some((3, Kind::Value, b"three".to_vec())));
    assert_eq!(m.get(b"k", 4), Some((4, Kind::Tombstone, vec![])));
    assert_eq!(m.get(b"k", MAX_SEQ), Some((4, Kind::Tombstone, vec![])));

    assert_eq!(
        collect(&m),
        vec![
            item(b"k", 4, Kind::Tombstone, b""),
            item(b"k", 3, Kind::Value, b"three"),
            item(b"k", 2, Kind::Tombstone, b""),
            item(b"k", 1, Kind::Value, b"one"),
        ]
    );
}

#[test]
fn tombstone_for_a_key_never_put_is_still_returned() {
    let m = Memtable::new();
    del(&m, b"never", 9);
    put(&m, b"other", 10, b"x");
    assert_eq!(m.get(b"never", MAX_SEQ), Some((9, Kind::Tombstone, vec![])));
    assert_eq!(m.get(b"never", 8), None);
}

// ---------------------------------------------------------------------------
// Key edge cases: empty, prefixes, FF bytes, maximum sizes
// ---------------------------------------------------------------------------

#[test]
fn get_matches_whole_keys_only() {
    let m = Memtable::new();
    put(&m, b"ab", 2, b"x");
    assert_eq!(m.get(b"a", MAX_SEQ), None);
    assert_eq!(m.get(b"abc", MAX_SEQ), None);
    assert_eq!(m.get(b"ab\0", MAX_SEQ), None);
    assert_eq!(m.get(b"aa\xFF", MAX_SEQ), None);
    assert_eq!(m.get(b"", MAX_SEQ), None);
    assert_eq!(m.get(b"ab", MAX_SEQ), Some((2, Kind::Value, b"x".to_vec())));

    // Newer versions of neighbouring keys do not leak into `ab`.
    put(&m, b"a", 9, b"a9");
    put(&m, b"abc", 9, b"abc9");
    put(&m, b"ab\0", 9, b"ab0");
    assert_eq!(m.get(b"ab", MAX_SEQ), Some((2, Kind::Value, b"x".to_vec())));
    assert_eq!(m.get(b"ab", 1), None);
}

#[test]
fn empty_key_and_empty_value_round_trip() {
    let m = Memtable::new();
    put(&m, b"", 1, b"");
    put(&m, b"", 2, b"not empty");
    put(&m, b"\0", 3, b"");
    assert_eq!(m.get(b"", 1), Some((1, Kind::Value, vec![])));
    assert_eq!(
        m.get(b"", MAX_SEQ),
        Some((2, Kind::Value, b"not empty".to_vec()))
    );
    assert_eq!(m.get(b"\0", MAX_SEQ), Some((3, Kind::Value, vec![])));
    assert_eq!(
        collect(&m),
        vec![
            item(b"", 2, Kind::Value, b"not empty"),
            item(b"", 1, Kind::Value, b""),
            item(b"\0", 3, Kind::Value, b""),
        ]
    );
}

#[test]
fn iter_orders_prefixes_and_ff_keys_by_unsigned_bytes_then_seq_desc() {
    let m = Memtable::new();
    // Inserted in a scrambled order on purpose.
    let inserts: &[(&[u8], Seq)] = &[
        (b"\xFF\xFF", 4),
        (b"a", 3),
        (b"\x7F", 12),
        (b"", 9),
        (b"a\0", 1),
        (b"\x80", 11),
        (b"\xFF", 2),
        (b"ab", 6),
        (b"a", 8),
        (b"\0", 5),
        (b"\xFF\xFF", 10),
        (b"b", 7),
        (b"a", 13),
        (b"\xFF\xFE", 14),
    ];
    for &(k, s) in inserts {
        put(&m, k, s, &s.to_le_bytes());
    }
    let order: &[(&[u8], Seq)] = &[
        (b"", 9),
        (b"\0", 5),
        (b"a", 13),
        (b"a", 8),
        (b"a", 3),
        (b"a\0", 1),
        (b"ab", 6),
        (b"b", 7),
        (b"\x7F", 12),
        (b"\x80", 11),
        (b"\xFF", 2),
        (b"\xFF\xFE", 14),
        (b"\xFF\xFF", 10),
        (b"\xFF\xFF", 4),
    ];
    let want: Vec<Item> = order
        .iter()
        .map(|&(k, s)| item(k, s, Kind::Value, &s.to_le_bytes()))
        .collect();
    assert_eq!(collect(&m), want);
    assert_eq!(m.max_seq(), 14);
}

#[test]
fn ff_keys_of_every_length_are_distinct() {
    let m = Memtable::new();
    let lens = [1usize, 2, 3, 4, 5, 8, 9, 255, 256, MAX_KEY_LEN];
    for (i, &len) in lens.iter().enumerate() {
        put(&m, &vec![0xFF; len], (i + 1) as Seq, &len.to_le_bytes());
    }
    for (i, &len) in lens.iter().enumerate() {
        assert_eq!(
            m.get(&vec![0xFF; len], MAX_SEQ),
            Some(((i + 1) as Seq, Kind::Value, len.to_le_bytes().to_vec())),
            "key of {len} FF bytes"
        );
    }
    assert_eq!(m.get(&[0xFF; 6], MAX_SEQ), None);
    assert_eq!(m.get(&vec![0xFF; MAX_KEY_LEN - 1], MAX_SEQ), None);
    let keys: Vec<usize> = collect(&m).iter().map(|e| e.0.len()).collect();
    assert_eq!(keys, lens.to_vec(), "FF keys sort by length");
}

#[test]
fn maximum_key_and_value_sizes() {
    let m = Memtable::new();
    let big_key: Vec<u8> = (0..MAX_KEY_LEN).map(|i| (i * 7 + 3) as u8).collect();
    let big_value: Vec<u8> = (0..MAX_VALUE_LEN).map(|i| (i * 13 + 1) as u8).collect();
    put(&m, &big_key, 1, &big_value);
    put(&m, b"small", 2, b"v");

    let got = m.get(&big_key, MAX_SEQ).expect("max-size entry present");
    assert_eq!(got.0, 1);
    assert_eq!(got.1, Kind::Value);
    assert!(got.2 == big_value, "max-size value round-trips");
    assert!(
        m.approximate_bytes() > MAX_KEY_LEN + MAX_VALUE_LEN + b"small".len(),
        "approximate_bytes {} below key+value bytes",
        m.approximate_bytes()
    );
    // The big key differs from its own prefix.
    assert_eq!(m.get(&big_key[..MAX_KEY_LEN - 1], MAX_SEQ), None);
}

#[test]
fn seq_extremes_one_and_max_seq() {
    let m = Memtable::new();
    put(&m, b"k", 1, b"first");
    put(&m, b"k", MAX_SEQ, b"last");
    assert_eq!(m.max_seq(), MAX_SEQ);
    assert_eq!(m.get(b"k", 0), None);
    assert_eq!(m.get(b"k", 1), Some((1, Kind::Value, b"first".to_vec())));
    assert_eq!(
        m.get(b"k", MAX_SEQ - 1),
        Some((1, Kind::Value, b"first".to_vec()))
    );
    assert_eq!(
        m.get(b"k", MAX_SEQ),
        Some((MAX_SEQ, Kind::Value, b"last".to_vec()))
    );
    assert_eq!(
        collect(&m),
        vec![
            item(b"k", MAX_SEQ, Kind::Value, b"last"),
            item(b"k", 1, Kind::Value, b"first"),
        ]
    );
}

// ---------------------------------------------------------------------------
// Batch numbering: op i of a batch at seq s is inserted at s + i
// ---------------------------------------------------------------------------

#[test]
fn batch_ops_inserted_at_consecutive_seqs_later_op_wins() {
    let mut b = WriteBatch::new();
    b.put(b"k", b"v1")
        .put(b"j", b"jv")
        .put(b"k", b"v2")
        .delete(b"k")
        .delete(b"j")
        .put(b"j", b"jv2");
    let s: Seq = 100;
    let m = Memtable::new();
    for (i, op) in BatchIter::new(b.body()).unwrap().enumerate() {
        let crate::batch::BatchOp::Point { kind, key, value } = op.unwrap() else {
            panic!("a point batch decodes to point ops");
        };
        m.insert(key, s + i as Seq, kind, value);
    }
    assert_eq!(m.max_seq(), s + u64::from(b.len()) - 1);
    assert_eq!(m.get(b"k", s - 1), None);
    assert_eq!(m.get(b"k", s), Some((s, Kind::Value, b"v1".to_vec())));
    assert_eq!(m.get(b"k", s + 1), Some((s, Kind::Value, b"v1".to_vec())));
    assert_eq!(
        m.get(b"k", s + 2),
        Some((s + 2, Kind::Value, b"v2".to_vec()))
    );
    assert_eq!(m.get(b"k", MAX_SEQ), Some((s + 3, Kind::Tombstone, vec![])));
    assert_eq!(m.get(b"j", s), None);
    assert_eq!(m.get(b"j", s + 4), Some((s + 4, Kind::Tombstone, vec![])));
    assert_eq!(
        m.get(b"j", MAX_SEQ),
        Some((s + 5, Kind::Value, b"jv2".to_vec()))
    );
    assert_eq!(
        collect(&m),
        vec![
            item(b"j", s + 5, Kind::Value, b"jv2"),
            item(b"j", s + 4, Kind::Tombstone, b""),
            item(b"j", s + 1, Kind::Value, b"jv"),
            item(b"k", s + 3, Kind::Tombstone, b""),
            item(b"k", s + 2, Kind::Value, b"v2"),
            item(b"k", s, Kind::Value, b"v1"),
        ]
    );
}

// ---------------------------------------------------------------------------
// Acceptance 3: approximate_bytes
// ---------------------------------------------------------------------------

#[test]
fn approximate_bytes_is_monotonic_and_covers_key_and_value_bytes() {
    let m = Memtable::new();
    let mut prev = m.approximate_bytes();
    let mut total = 0usize;
    let mut rng = SimRng::new(0x003A);
    for i in 0..2000u64 {
        let klen = rng.below(40) as usize;
        let key: Vec<u8> = (0..klen).map(|_| rng.next_u64() as u8).collect();
        let tomb = rng.chance(1, 5);
        let vlen = if tomb { 0 } else { rng.below(300) as usize };
        let value: Vec<u8> = (0..vlen).map(|_| rng.next_u64() as u8).collect();
        let kind = if tomb { Kind::Tombstone } else { Kind::Value };
        m.insert(&key, i + 1, kind, &value);
        total += key.len() + value.len();
        let now = m.approximate_bytes();
        assert!(
            now >= prev,
            "insert {i}: approximate_bytes went down from {prev} to {now}"
        );
        assert!(
            now >= total,
            "insert {i}: approximate_bytes {now} below total key+value bytes {total}"
        );
        prev = now;
    }
}

#[test]
fn approximate_bytes_never_decreases_for_empty_keys_and_values() {
    let m = Memtable::new();
    let mut prev = m.approximate_bytes();
    for seq in 1..=100u64 {
        if seq % 2 == 0 {
            del(&m, b"", seq);
        } else {
            put(&m, b"", seq, b"");
        }
        let now = m.approximate_bytes();
        assert!(now >= prev, "seq {seq}: {prev} -> {now}");
        prev = now;
    }
}

// ---------------------------------------------------------------------------
// iter() is an owned snapshot
// ---------------------------------------------------------------------------

/// The iterator is owned: it outlives the memtable it came from.
#[test]
fn iter_outlives_the_memtable() {
    let it = {
        let m = Memtable::new();
        put(&m, b"b", 2, b"2");
        put(&m, b"a", 1, b"1");
        m.iter()
    };
    let got: Vec<Item> = it.collect();
    assert_eq!(
        got,
        vec![
            item(b"a", 1, Kind::Value, b"1"),
            item(b"b", 2, Kind::Value, b"2")
        ]
    );
}

/// §P2 calls `iter` "an owned snapshot iterator"; this test reads that as
/// "reflects the entries present when `iter` was called". Inserts after
/// that must not appear in it.
#[test]
fn iter_does_not_see_later_inserts() {
    let m = Memtable::new();
    put(&m, b"a", 1, b"1");
    put(&m, b"c", 2, b"2");
    let it = m.iter();
    put(&m, b"b", 3, b"3");
    put(&m, b"a", 4, b"4");
    del(&m, b"c", 5);
    let got: Vec<Item> = it.collect();
    assert_eq!(
        got,
        vec![
            item(b"a", 1, Kind::Value, b"1"),
            item(b"c", 2, Kind::Value, b"2")
        ]
    );
    assert_eq!(collect(&m).len(), 5);
}

// ---------------------------------------------------------------------------
// Acceptance 1: differential test against a naive model
// ---------------------------------------------------------------------------

/// The naive model: every insert, in insertion order.
#[derive(Debug, Default)]
struct Model {
    entries: Vec<Item>,
}

impl Model {
    fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        self.entries
            .iter()
            .filter(|e| e.0 == key && e.1 <= snapshot)
            .max_by_key(|e| e.1)
            .map(|e| (e.1, e.2, e.3.clone()))
    }

    fn sorted(&self) -> Vec<Item> {
        let mut v = self.entries.clone();
        sort_internal(&mut v);
        v
    }

    fn max_seq(&self) -> Seq {
        self.entries.iter().map(|e| e.1).max().unwrap_or(0)
    }
}

const ALPHABET: &[u8] = &[0x00, 0x01, b'a', b'b', 0x7F, 0x80, 0xFE, 0xFF];

fn gen_key(rng: &mut SimRng) -> Vec<u8> {
    match rng.below(10) {
        0 => vec![],
        1 => vec![0xFF; 1 + rng.below(6) as usize],
        2 => vec![0x00; 1 + rng.below(3) as usize],
        3 => {
            let len = 1 + rng.below(40) as usize;
            (0..len).map(|_| rng.next_u64() as u8).collect()
        }
        _ => {
            let len = rng.below(7) as usize;
            (0..len)
                .map(|_| ALPHABET[rng.below(ALPHABET.len() as u64) as usize])
                .collect()
        }
    }
}

fn gen_value(rng: &mut SimRng) -> Vec<u8> {
    let len = match rng.below(10) {
        0 => 0,
        1 => rng.below(1024) as usize,
        _ => rng.below(24) as usize,
    };
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

/// Keys to probe with `get`: the pool, near neighbours of pool keys, and
/// random keys that were (almost surely) never inserted.
fn probe_keys(pool: &[Vec<u8>], rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut set: BTreeSet<Vec<u8>> = pool.iter().cloned().collect();
    for k in pool {
        let mut ext = k.clone();
        ext.push(0);
        set.insert(ext);
        let mut ext_ff = k.clone();
        ext_ff.push(0xFF);
        set.insert(ext_ff);
        if !k.is_empty() {
            set.insert(k[..k.len() - 1].to_vec());
        }
    }
    for _ in 0..8 {
        set.insert(gen_key(rng));
    }
    set.into_iter().collect()
}

/// Snapshots to probe: fixed edges, every inserted seq and its neighbours
/// (sampled when there are many), and random values.
fn probe_snapshots(model: &Model, rng: &mut SimRng) -> Vec<Seq> {
    let mut set: BTreeSet<Seq> = [0, 1, 2, MAX_SEQ - 1, MAX_SEQ].into_iter().collect();
    let seqs: Vec<Seq> = model.entries.iter().map(|e| e.1).collect();
    let sample = |rng: &mut SimRng| seqs[rng.below(seqs.len() as u64) as usize];
    if !seqs.is_empty() {
        for _ in 0..seqs.len().min(24) {
            let s = sample(rng);
            set.insert(s);
            set.insert(s - 1);
            set.insert((s + 1).min(MAX_SEQ));
        }
        let max = model.max_seq();
        for _ in 0..8 {
            set.insert(rng.below(max.saturating_add(2).min(MAX_SEQ)));
        }
    }
    set.into_iter().collect()
}

fn check_against_model(m: &Memtable, model: &Model, pool: &[Vec<u8>], rng: &mut SimRng, at: &str) {
    assert_eq!(m.is_empty(), model.entries.is_empty(), "{at}: is_empty");
    assert_eq!(m.max_seq(), model.max_seq(), "{at}: max_seq");

    let got = collect(m);
    let want = model.sorted();
    assert_internal_order(&got, at);
    if got != want {
        let first = got
            .iter()
            .zip(&want)
            .position(|(g, w)| g != w)
            .unwrap_or(got.len().min(want.len()));
        panic!(
            "{at}: iter differs from model at entry {first} (got {} entries, want {}): got {:?}, want {:?}",
            got.len(),
            want.len(),
            got.get(first),
            want.get(first)
        );
    }

    let keys = probe_keys(pool, rng);
    let snaps = probe_snapshots(model, rng);
    for k in &keys {
        for &s in &snaps {
            assert_eq!(
                m.get(k, s),
                model.get(k, s),
                "{at}: get(key {k:?}, snapshot {s})"
            );
        }
    }
}

fn run_differential(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x6D65_6D74_6162_6C65);

    // A small key pool so most keys get many versions.
    let pool: Vec<Vec<u8>> = {
        let n = 1 + rng.below(24);
        let set: BTreeSet<Vec<u8>> = (0..n).map(|_| gen_key(&mut rng)).collect();
        set.into_iter().collect()
    };

    // Ops in batches. Op i of a batch at seq s gets s + i; batches may leave
    // gaps between them (seqs consumed elsewhere).
    let n_ops = 1 + rng.below(400) as usize;
    let mut rel: Vec<(Seq, Vec<u8>, Kind, Vec<u8>)> = Vec::with_capacity(n_ops);
    let mut next: Seq = 0;
    while rel.len() < n_ops {
        let batch = (1 + rng.below(5) as usize).min(n_ops - rel.len());
        for _ in 0..batch {
            let key = pool[rng.below(pool.len() as u64) as usize].clone();
            let (kind, value) = if rng.chance(1, 4) {
                (Kind::Tombstone, Vec::new())
            } else {
                (Kind::Value, gen_value(&mut rng))
            };
            rel.push((next, key, kind, value));
            next += 1;
        }
        if rng.chance(1, 5) {
            next += rng.below(10);
        }
    }
    let last_rel = rel.last().unwrap().0;
    // Usually small seqs; sometimes the last op lands exactly on MAX_SEQ.
    let base: Seq = if rng.chance(1, 8) {
        MAX_SEQ - last_rel
    } else {
        1 + rng.below(1000)
    };
    let mut ops: Vec<Item> = rel
        .into_iter()
        .map(|(r, k, kind, v)| (k, base + r, kind, v))
        .collect();

    // Mostly in seq order (as the write path inserts); sometimes shuffled,
    // since the rules do not depend on insertion order.
    if rng.chance(1, 4) {
        for i in (1..ops.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            ops.swap(i, j);
        }
    }

    let m = Memtable::new();
    let mut model = Model::default();
    check_against_model(&m, &model, &pool, &mut rng, "empty");

    let mut prev_bytes = m.approximate_bytes();
    let mut total_bytes = 0usize;
    for (i, op) in ops.iter().enumerate() {
        m.insert(&op.0, op.1, op.2, &op.3);
        model.entries.push(op.clone());
        total_bytes += op.0.len() + op.3.len();

        let now = m.approximate_bytes();
        assert!(
            now >= prev_bytes,
            "after insert {i}: approximate_bytes went down from {prev_bytes} to {now}"
        );
        assert!(
            now >= total_bytes,
            "after insert {i}: approximate_bytes {now} below key+value bytes {total_bytes}"
        );
        prev_bytes = now;

        if i + 1 == ops.len() || rng.chance(1, 60) {
            check_against_model(&m, &model, &pool, &mut rng, &format!("after insert {i}"));
        }
    }
}

#[test]
fn differential_against_naive_model() {
    for_each_seed("differential_against_naive_model", run_differential);
}

/// Many versions of very few keys: deep version chains.
#[test]
fn differential_deep_version_chains() {
    for_each_seed("differential_deep_version_chains", |seed| {
        let mut rng = SimRng::new(seed ^ 0xDEE9);
        let keys: [&[u8]; 3] = [b"", b"k", b"\xFF\xFF\xFF\xFF\xFF"];
        let m = Memtable::new();
        let mut model = Model::default();
        let mut seq: Seq = 1 + rng.below(5);
        for _ in 0..300 {
            let key = keys[rng.below(3) as usize];
            let (kind, value) = if rng.chance(1, 3) {
                (Kind::Tombstone, Vec::new())
            } else {
                (Kind::Value, seq.to_le_bytes().to_vec())
            };
            m.insert(key, seq, kind, &value);
            model.entries.push((key.to_vec(), seq, kind, value));
            seq += 1 + rng.below(3);
        }
        let pool: Vec<Vec<u8>> = keys.iter().map(|k| k.to_vec()).collect();
        check_against_model(&m, &model, &pool, &mut rng, "deep chains");
        // Every snapshot from 0 to past the end, for every key.
        for s in 0..=seq + 1 {
            for k in keys {
                assert_eq!(m.get(k, s), model.get(k, s), "get(key {k:?}, snapshot {s})");
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Acceptance 4: one writer, concurrent readers, no torn entries
// ---------------------------------------------------------------------------

const CONC_KEYS: u64 = 16;
const CONC_OPS: u64 = 4000;
const CONC_READERS: usize = 3;

fn conc_key(idx: u64) -> Vec<u8> {
    let mut k = b"key-".to_vec();
    k.push(idx as u8);
    if idx.is_multiple_of(3) {
        k.extend_from_slice(&[0xFF; 3]);
    }
    k
}

/// The entry the writer inserts at `seq`: key, kind and a value whose bytes
/// all depend on `seq`, so a torn or mixed-up entry is detectable.
fn conc_entry(seq: Seq) -> (u64, Kind, Vec<u8>) {
    let idx = seq % CONC_KEYS;
    if seq.is_multiple_of(7) {
        return (idx, Kind::Tombstone, Vec::new());
    }
    let len = 8 + (seq * 37 % 300) as usize;
    let mut v = seq.to_le_bytes().to_vec();
    v.extend((8..len).map(|j| (seq.wrapping_mul(31).wrapping_add(j as u64) ^ (seq >> 3)) as u8));
    (idx, Kind::Value, v)
}

/// Panics unless `(key, seq, kind, value)` is exactly what the writer
/// inserted at `seq`.
fn check_conc_entry(key: &[u8], seq: Seq, kind: Kind, value: &[u8], ctx: &str) {
    assert!(
        (1..=CONC_OPS).contains(&seq),
        "{ctx}: seq {seq} was never written"
    );
    let (idx, want_kind, want_value) = conc_entry(seq);
    assert_eq!(
        key,
        conc_key(idx).as_slice(),
        "{ctx}: seq {seq} under the wrong key"
    );
    assert_eq!(kind, want_kind, "{ctx}: seq {seq} has the wrong kind");
    assert!(
        value == want_value.as_slice(),
        "{ctx}: seq {seq} has a torn value ({} bytes, want {})",
        value.len(),
        want_value.len()
    );
}

/// Sets the flag when dropped, so readers stop even if the writer panics.
struct DoneOnDrop<'a>(&'a AtomicBool);

impl Drop for DoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, AtomicOrdering::Release);
    }
}

fn conc_writer(m: &Memtable, done: &AtomicBool) {
    let _done = DoneOnDrop(done);
    for seq in 1..=CONC_OPS {
        let (idx, kind, value) = conc_entry(seq);
        m.insert(&conc_key(idx), seq, kind, &value);
    }
}

fn conc_reader(m: &Memtable, done: &AtomicBool, id: usize) {
    let mut rng = SimRng::new(0xC0C0 + id as u64);
    let mut newest = [0u64; CONC_KEYS as usize];
    let mut iter_len = 0usize;
    let mut max_seen = 0u64;
    let mut round = 0u64;
    loop {
        // Read `done` before the round so the last round runs after the
        // writer finished.
        let finished = done.load(AtomicOrdering::Acquire);
        round += 1;

        let ms = m.max_seq();
        assert!(ms <= CONC_OPS, "reader {id}: max_seq {ms} never written");
        assert!(
            ms >= max_seen,
            "reader {id}: max_seq went back from {max_seen} to {ms}"
        );
        max_seen = ms;

        for _ in 0..16 {
            let idx = rng.below(CONC_KEYS);
            let key = conc_key(idx);
            if let Some((seq, kind, value)) = m.get(&key, MAX_SEQ) {
                let ctx = format!("reader {id} get(key {idx}, MAX_SEQ)");
                check_conc_entry(&key, seq, kind, &value, &ctx);
                assert!(
                    seq >= newest[idx as usize],
                    "{ctx}: newest version went back from {} to {seq}",
                    newest[idx as usize]
                );
                newest[idx as usize] = seq;
            }
            let snap = rng.below(CONC_OPS + 2);
            if let Some((seq, kind, value)) = m.get(&key, snap) {
                let ctx = format!("reader {id} get(key {idx}, snapshot {snap})");
                assert!(seq <= snap, "{ctx}: returned seq {seq} above the snapshot");
                check_conc_entry(&key, seq, kind, &value, &ctx);
            }
        }

        if round.is_multiple_of(8) || finished {
            let items = collect(m);
            let ctx = format!("reader {id} iter");
            assert_internal_order(&items, &ctx);
            for e in &items {
                check_conc_entry(&e.0, e.1, e.2, &e.3, &ctx);
            }
            assert!(
                items.len() >= iter_len,
                "{ctx}: entries disappeared ({iter_len} then {})",
                items.len()
            );
            iter_len = items.len();
        }

        if finished {
            break;
        }
    }
}

#[test]
fn one_writer_and_concurrent_readers_see_no_torn_entries() {
    let m = Memtable::new();
    let done = AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| conc_writer(&m, &done));
        for id in 0..CONC_READERS {
            let (m, done) = (&m, &done);
            s.spawn(move || conc_reader(m, done, id));
        }
    });

    // After the writer is done, everything it wrote is there exactly.
    assert_eq!(m.max_seq(), CONC_OPS);
    let mut want: Vec<Item> = (1..=CONC_OPS)
        .map(|seq| {
            let (idx, kind, value) = conc_entry(seq);
            (conc_key(idx), seq, kind, value)
        })
        .collect();
    sort_internal(&mut want);
    assert!(
        collect(&m) == want,
        "final iter differs from what the writer wrote"
    );
}

/// §P2 calls `iter` an owned *snapshot* iterator. With one writer inserting
/// in seq order, a snapshot holds exactly seqs `1..=n` for some `n`. This
/// reading of "snapshot" is the tests' interpretation; strike this test if
/// the maintainer rules that `iter` need not be a consistent snapshot
/// while inserts run.
#[test]
fn iter_is_a_consistent_snapshot_under_concurrent_inserts() {
    let m = Memtable::new();
    let done = AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| conc_writer(&m, &done));
        s.spawn(|| {
            loop {
                let finished = done.load(AtomicOrdering::Acquire);
                let items = collect(&m);
                let mut seqs: Vec<Seq> = items.iter().map(|e| e.1).collect();
                seqs.sort_unstable();
                let n = seqs.len() as Seq;
                assert!(
                    seqs.iter().copied().eq(1..=n),
                    "iter is not a prefix of the writes: {} entries, max seq {:?}",
                    n,
                    seqs.last()
                );
                if finished {
                    assert_eq!(n, CONC_OPS);
                    break;
                }
            }
        });
    });
}
