//! Slice F1 tests (`the design notes`):
//! `Memtable::range(start)` and the scans built on it.
//!
//! - Acceptance 2: a seeded differential test of `range(start)` plus the
//!   engine-side visibility filter against a `BTreeMap` model, with random
//!   starts and snapshots, the empty key, `0xFF` keys and 1,024-byte keys.
//!   The same model also checks `Db::scan_at` over a memtable-resident store,
//!   where the engine's own filter runs.
//! - Acceptance 3: one writer and 4 reader threads; every scan at snapshot
//!   `s` equals the model at `s`, and no entry is torn.
//! - Acceptance 6, first canary: a comparator without the seq tie-break
//!   fails the differential check.
//! - Unit tests: seek position at boundaries, all versions of the start key
//!   (including seq `MAX_SEQ`), `0xFF` and maximum-size keys, long version
//!   chains (buffer refills inside one key), the iterator outliving the
//!   caller's `Arc`, and inserts made while an iterator is open.
//!
//! Seeds: `GLUON_MEMTABLE_SEEDS=n` sets every seeded test's count, and
//! `GLUON_MEMTABLE_SEED=n` replays one seed. A failure names its seed.
//!
//! Readings of the slice these tests rely on:
//! - `range` yields every version (tombstones included) of every user key
//!   `>= start`, in internal order. It hides nothing; visibility is the
//!   caller's filter.
//! - Inserts made after `range` was called may or may not appear. Nothing
//!   here asserts either way; what is asserted is that output stays in
//!   strictly increasing internal order, never loses an entry that was
//!   present when the iterator was created, and is exact once filtered at a
//!   snapshot no newer than the last insert before creation.
//! - The memtable has no persisted format and does no I/O, so there are no
//!   golden-bytes, corruption or crash tests here.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::thread;

use crossbeam_skiplist::SkipMap;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq, cmp_internal};
use gluon_storage::memtable::{MemRange, Memtable};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

/// The largest key: 1 KiB, engine-wide (decision Q1, API-12; slice 033).
/// Written out rather than taken from `key::MAX_KEY_LEN` so that the
/// maximum-size scenarios pin the limit.
const MAX_KEY_LEN: usize = 1024;

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;
/// Per user key, its versions as `(seq, kind, value)`.
type Versions = BTreeMap<Vec<u8>, Vec<(Seq, Kind, Vec<u8>)>>;
/// Live pairs.
type State = BTreeMap<Vec<u8>, Vec<u8>>;

// ---------------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------------

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_MEMTABLE_SEED") {
        return vec![s.trim().parse().expect("GLUON_MEMTABLE_SEED must be a u64")];
    }
    let n: u64 = env::var("GLUON_MEMTABLE_SEEDS")
        .map(|s| {
            s.trim()
                .parse()
                .expect("GLUON_MEMTABLE_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "non-string panic".to_string())
}

/// Runs `f` for each seed; a panic is re-raised naming the seed.
fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_MEMTABLE_SEED={seed}): {}",
                panic_text(&*e)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[allow(dead_code)]
fn assert_send_static<T: Send + 'static>() {}
#[allow(dead_code)]
fn interface_bounds() {
    // The iterator owns what it needs (an `Arc` of the memtable), so it can
    // be moved into a merging iterator and outlive the caller's borrow.
    assert_send_static::<MemRange>();
}

fn mem() -> Arc<Memtable> {
    Arc::new(Memtable::new())
}

fn item(key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Item {
    (key.to_vec(), seq, kind, value.to_vec())
}

fn insert(m: &Memtable, e: &Item) {
    m.insert(&e.0, e.1, e.2, &e.3);
}

fn range(m: &Arc<Memtable>, start: &[u8]) -> Vec<Item> {
    m.range(start).collect()
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..12], k.len())
    } else {
        format!("{k:02x?}")
    }
}

fn show_item(e: &Item) -> String {
    format!("({}, seq {}, {:?}, {} B)", show(&e.0), e.1, e.2, e.3.len())
}

/// The entries of `all` whose user key is `>= start`, in internal order:
/// what `range(start)` must yield. Written independently of the memtable.
fn expected(all: &[Item], start: &[u8]) -> Vec<Item> {
    let mut v: Vec<Item> = all
        .iter()
        .filter(|e| e.0.as_slice() >= start)
        .cloned()
        .collect();
    v.sort_by(|a, b| cmp_internal(&a.0, a.1, &b.0, b.1));
    v
}

/// `Err` describing the first difference between two item lists.
fn diff_items(got: &[Item], want: &[Item]) -> Result<(), String> {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return Err(format!(
                "first difference at {i}: got {}, want {}",
                show_item(g),
                show_item(w)
            ));
        }
    }
    if got.len() != want.len() {
        let extra = got
            .get(want.len())
            .or(want.get(got.len()))
            .map(show_item)
            .unwrap_or_default();
        return Err(format!(
            "got {} entries, want {} (first unmatched: {extra})",
            got.len(),
            want.len()
        ));
    }
    Ok(())
}

fn assert_items(got: &[Item], want: &[Item], ctx: &str) {
    if let Err(e) = diff_items(got, want) {
        panic!("{ctx}: {e}");
    }
}

/// The engine-side visibility filter over a stream in internal order: per
/// user key, the first entry with `seq <= snapshot` decides; tombstones
/// hide the key. Entries with `seq > snapshot` are skipped. Stops after
/// `limit` pairs.
fn visible(stream: impl IntoIterator<Item = Item>, snapshot: Seq, limit: usize) -> Pairs {
    let mut out = Vec::new();
    let mut decided: Option<Vec<u8>> = None;
    for (key, seq, kind, value) in stream {
        if out.len() >= limit {
            break;
        }
        if seq > snapshot || decided.as_deref() == Some(key.as_slice()) {
            continue;
        }
        if kind == Kind::Value {
            out.push((key.clone(), value));
        }
        decided = Some(key);
    }
    out
}

fn diff_pairs(got: &Pairs, want: &Pairs) -> Result<(), String> {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return Err(format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            ));
        }
    }
    if got.len() != want.len() {
        return Err(format!("got {} pairs, want {}", got.len(), want.len()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[test]
fn range_of_an_empty_memtable_is_empty() {
    let m = mem();
    for start in [
        &b""[..],
        b"\0",
        b"a",
        &[0xFF; 4][..],
        &[0xFF; 1024][..],
        &vec![0xFF; MAX_KEY_LEN][..],
    ] {
        assert_items(&range(&m, start), &[], &format!("start {}", show(start)));
    }
}

/// Keys around a shared prefix; for every start, `range` begins at the
/// first user key `>= start` and yields every later entry in internal
/// order, tombstones included.
#[test]
fn range_starts_at_the_first_user_key_at_or_after_start() {
    let m = mem();
    let all = vec![
        item(b"a", 3, Kind::Value, b"a3"),
        item(b"a", 1, Kind::Value, b"a1"),
        item(b"ab", 2, Kind::Tombstone, b""),
        item(b"ab", 4, Kind::Value, b"ab4"),
        item(b"ab\0", 5, Kind::Value, b"ab0"),
        item(b"abc", 6, Kind::Value, b""),
        item(b"abc", 9, Kind::Tombstone, b""),
        item(b"b", 7, Kind::Value, b"b7"),
        item(b"b\x80", 8, Kind::Value, b"b80"),
    ];
    for e in &all {
        insert(&m, e);
    }
    let starts: [&[u8]; 17] = [
        b"", b"\0", b"a", b"a\0", b"aa", b"ab", b"ab\0", b"ab\0\0", b"ab\x01", b"abb", b"abc",
        b"abc\0", b"abd", b"b", b"b\x7F", b"b\x80", b"c",
    ];
    for start in starts {
        assert_items(
            &range(&m, start),
            &expected(&all, start),
            &format!("start {}", show(start)),
        );
    }
    assert_items(&range(&m, &[0xFF]), &[], "start [ff]");
}

/// The start key's versions all appear, newest first, including one at
/// `MAX_SEQ` and one at seq 1. A seek to `(start, s)` for any `s < MAX_SEQ`
/// would drop the newest.
#[test]
fn range_from_a_key_yields_all_its_versions_newest_first() {
    let m = mem();
    let all = vec![
        item(b"k", 5, Kind::Value, b"5"),
        item(b"k", MAX_SEQ, Kind::Value, b"max"),
        item(b"k", 1, Kind::Value, b"1"),
        item(b"k", 3, Kind::Tombstone, b""),
        item(b"j", MAX_SEQ - 1, Kind::Value, b"j"),
        item(b"k\0", 2, Kind::Value, b"k0"),
    ];
    for e in &all {
        insert(&m, e);
    }
    let got = range(&m, b"k");
    assert_items(
        &got,
        &[
            item(b"k", MAX_SEQ, Kind::Value, b"max"),
            item(b"k", 5, Kind::Value, b"5"),
            item(b"k", 3, Kind::Tombstone, b""),
            item(b"k", 1, Kind::Value, b"1"),
            item(b"k\0", 2, Kind::Value, b"k0"),
        ],
        "range(k)",
    );
    assert_eq!(visible(got.clone(), MAX_SEQ, usize::MAX).len(), 2);
    assert_eq!(
        visible(got.clone(), 4, usize::MAX),
        vec![(b"k\0".to_vec(), b"k0".to_vec())],
        "at snapshot 4 the tombstone at 3 hides k"
    );
    assert_eq!(
        visible(got, 2, usize::MAX),
        vec![
            (b"k".to_vec(), b"1".to_vec()),
            (b"k\0".to_vec(), b"k0".to_vec())
        ]
    );
}

/// The empty key is the smallest key; `range(b"")` starts with its
/// versions, and any non-empty start skips them.
#[test]
fn empty_key_and_empty_start() {
    let m = mem();
    let all = vec![
        item(b"", 2, Kind::Value, b"e2"),
        item(b"", 7, Kind::Tombstone, b""),
        item(b"", 1, Kind::Value, b""),
        item(b"\0", 3, Kind::Value, b"z"),
        item(b"x", 4, Kind::Value, b"x"),
    ];
    for e in &all {
        insert(&m, e);
    }
    assert_items(&range(&m, b""), &expected(&all, b""), "start empty");
    assert_eq!(range(&m, b"").len(), 5);
    assert_items(&range(&m, b"\0"), &expected(&all, b"\0"), "start [00]");
    assert_eq!(range(&m, b"\0")[0].0, b"\0".to_vec());
}

/// Runs of `0xFF` are ordered by length, and a start of `0xFF` bytes seeks
/// among them by unsigned byte order.
#[test]
fn ff_keys_seek_by_unsigned_bytes() {
    let m = mem();
    let mut all = Vec::new();
    let mut seq = 0;
    for len in 1..=6 {
        for _ in 0..2 {
            seq += 1;
            all.push(item(&vec![0xFF; len], seq, Kind::Value, &[len as u8]));
        }
    }
    for k in [
        &[0xFE][..],
        &[0xFE, 0xFF],
        &[0xFF, 0x00],
        &[0xFF, 0xFF, 0x00],
        &[0xFF, 0xFF, 0xFE],
        &[0x7F],
        &[0x80],
    ] {
        seq += 1;
        all.push(item(k, seq, Kind::Value, k));
    }
    for e in &all {
        insert(&m, e);
    }
    for start in [
        &[][..],
        &[0x7F, 0xFF],
        &[0x80],
        &[0xFE, 0xFF, 0xFF],
        &[0xFF],
        &[0xFF, 0x00],
        &[0xFF, 0x01],
        &[0xFF, 0xFF],
        &[0xFF, 0xFF, 0xFF],
        &[0xFF; 6],
        &[0xFF; 7],
    ] {
        assert_items(
            &range(&m, start),
            &expected(&all, start),
            &format!("start {}", show(start)),
        );
    }
    assert!(range(&m, &[0xFF; 7]).is_empty());
}

/// Keys of `MAX_KEY_LEN` bytes, differing only in the last byte, and starts
/// of that size.
#[test]
fn maximum_size_keys_and_starts() {
    let m = mem();
    let base = vec![0xFF; MAX_KEY_LEN];
    let mut lo = base.clone();
    lo[MAX_KEY_LEN - 1] = 0xFE;
    let mut short = base.clone();
    short.pop();
    let all = vec![
        item(&base, 1, Kind::Value, b"max"),
        item(&base, 4, Kind::Tombstone, b""),
        item(&lo, 2, Kind::Value, b"lo"),
        item(&short, 3, Kind::Value, b"short"),
        item(&[0xFF; 1024], 5, Kind::Value, b"kib"),
    ];
    for e in &all {
        insert(&m, e);
    }
    for start in [&[0xFF; 1024][..], &short, &lo, &base, b""] {
        assert_items(
            &range(&m, start),
            &expected(&all, start),
            &format!("start {}", show(start)),
        );
    }
    let mut past = base.clone();
    past.push(0);
    assert!(range(&m, &past).is_empty());
}

/// The iterator keeps the memtable alive: it works after the caller drops
/// its `Arc`.
#[test]
fn range_outlives_the_callers_arc() {
    let m = mem();
    let all = vec![
        item(b"a", 1, Kind::Value, b"1"),
        item(b"b", 2, Kind::Value, b"2"),
        item(b"c", 3, Kind::Tombstone, b""),
    ];
    for e in &all {
        insert(&m, e);
    }
    let it = m.range(b"b");
    drop(m);
    let got: Vec<Item> = it.collect();
    assert_items(&got, &expected(&all, b"b"), "after drop");
}

/// Hundreds of keys and a 300-version chain on one key, so that any bounded
/// buffer refills inside a key and between keys. Every start, every prefix
/// length.
#[test]
fn long_ranges_and_long_version_chains() {
    let m = mem();
    let mut all = Vec::new();
    let mut seq: Seq = 0;
    for i in 0..400u32 {
        let key = format!("k{i:05}").into_bytes();
        let versions = if i == 200 { 300 } else { 1 + i % 3 };
        for _ in 0..versions {
            seq += 1;
            let kind = if seq.is_multiple_of(11) {
                Kind::Tombstone
            } else {
                Kind::Value
            };
            let value = if kind == Kind::Value {
                seq.to_le_bytes().to_vec()
            } else {
                Vec::new()
            };
            all.push((key.clone(), seq, kind, value));
        }
    }
    for e in &all {
        insert(&m, e);
    }
    let mut starts: Vec<Vec<u8>> = (0..400u32)
        .step_by(7)
        .map(|i| format!("k{i:05}").into_bytes())
        .collect();
    starts.push(b"k00200".to_vec());
    starts.push(b"k00200\0".to_vec());
    starts.push(b"k001995".to_vec());
    for start in &starts {
        let want = expected(&all, start);
        assert_items(&range(&m, start), &want, &format!("start {}", show(start)));
    }
    // Stopping early gives a prefix, at every length through the long chain.
    let want = expected(&all, b"k00199");
    for n in 0..=want.len().min(400) {
        let got: Vec<Item> = m.range(b"k00199").take(n).collect();
        assert_items(&got, &want[..n], &format!("take({n}) from k00199"));
    }
}

/// Inserts made while an iterator is open, before and after its cursor and
/// on the key under it: output stays strictly increasing, nothing present
/// at creation is lost, and filtering at the creation seq is exact.
#[test]
fn inserts_during_iteration_keep_order_and_lose_nothing() {
    for_each_seed("inserts_during_iteration", 16, |seed| {
        let mut rng = SimRng::new(seed ^ 0x1D7E_57A2);
        let m = mem();
        let pool = key_pool(&mut rng);
        let mut all: Vec<Item> = Vec::new();
        let mut seq: Seq = 0;
        let initial = 50 + rng.below(200);
        for _ in 0..initial {
            seq += 1;
            let e = gen_op(&mut rng, &pool, seq);
            insert(&m, &e);
            all.push(e);
        }
        let at_open = seq;
        let start = gen_start(&mut rng, &pool);
        let present = expected(&all, &start);

        let mut it = m.range(&start);
        let mut got: Vec<Item> = Vec::new();
        loop {
            for _ in 0..rng.below(4) {
                seq += 1;
                let e = gen_op(&mut rng, &pool, seq);
                insert(&m, &e);
                all.push(e);
            }
            let Some(e) = it.next() else { break };
            got.push(e);
        }
        let ctx = format!("seed {seed} start {}", show(&start));

        for w in got.windows(2) {
            assert_eq!(
                cmp_internal(&w[0].0, w[0].1, &w[1].0, w[1].1),
                Ordering::Less,
                "{ctx}: not strictly increasing: {} then {}",
                show_item(&w[0]),
                show_item(&w[1])
            );
        }
        for e in &got {
            assert!(
                e.0.as_slice() >= start.as_slice(),
                "{ctx}: yielded {} below the start",
                show_item(e)
            );
            assert!(
                all.iter().any(|a| a == e),
                "{ctx}: yielded {} which was never inserted",
                show_item(e)
            );
        }
        let before: Vec<Item> = got.iter().filter(|e| e.1 <= at_open).cloned().collect();
        assert_items(
            &before,
            &present,
            &format!("{ctx}: entries present at open"),
        );
        for snap in [0, 1, at_open / 2, at_open] {
            let want = visible(present.clone(), snap, usize::MAX);
            let have = visible(got.clone(), snap, usize::MAX);
            if let Err(e) = diff_pairs(&have, &want) {
                panic!("{ctx}: visible at {snap}: {e}");
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

const ALPHABET: &[u8] = &[0x00, 0x01, b'a', b'b', 0x7F, 0x80, 0xFE, 0xFF];

fn rand_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// One key: empty, `0xFF` runs, `0x00` runs, short keys from a small
/// alphabet, random bytes, or 1,024-byte keys that share long prefixes.
fn gen_key(rng: &mut SimRng) -> Vec<u8> {
    match rng.below(12) {
        0 => vec![],
        1 => vec![0xFF; 1 + rng.below(8) as usize],
        2 => vec![0x00; 1 + rng.below(3) as usize],
        3 => {
            let n = 1 + rng.below(40) as usize;
            rand_bytes(rng, n)
        }
        4 => vec![0xFF; 1024],
        5 | 6 => {
            // 1,024 bytes: a shared filler, one differing byte late in the
            // key, so comparisons run through long common prefixes.
            let fill = [0x00, b'p', 0xFF][rng.below(3) as usize];
            let mut k = vec![fill; 1024];
            let at = 1024 - 1 - rng.below(48) as usize;
            k[at] = ALPHABET[rng.below(ALPHABET.len() as u64) as usize];
            k
        }
        _ => {
            let n = rng.below(7) as usize;
            (0..n)
                .map(|_| ALPHABET[rng.below(ALPHABET.len() as u64) as usize])
                .collect()
        }
    }
}

fn gen_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(10) {
        0 => 0,
        1 => rng.below(1024) as usize,
        _ => rng.below(24) as usize,
    };
    rand_bytes(rng, n)
}

/// A pool of distinct keys; the first three are hot, so most keys collect
/// many versions.
fn key_pool(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
    let want = 6 + rng.below(30) as usize;
    while set.len() < want {
        set.insert(gen_key(rng));
    }
    let mut v: Vec<Vec<u8>> = set.into_iter().collect();
    // Seeded shuffle so the hot keys are not always the smallest.
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
    v
}

fn pick_key(rng: &mut SimRng, pool: &[Vec<u8>]) -> Vec<u8> {
    if rng.chance(1, 2) {
        pool[rng.below(3.min(pool.len()) as u64) as usize].clone()
    } else {
        pool[rng.below(pool.len() as u64) as usize].clone()
    }
}

fn gen_op(rng: &mut SimRng, pool: &[Vec<u8>], seq: Seq) -> Item {
    let key = pick_key(rng, pool);
    if rng.chance(1, 5) {
        (key, seq, Kind::Tombstone, Vec::new())
    } else {
        (key, seq, Kind::Value, gen_value(rng))
    }
}

/// A start: a pool key, a near neighbour of one, or a fresh key.
fn gen_start(rng: &mut SimRng, pool: &[Vec<u8>]) -> Vec<u8> {
    let k = pool[rng.below(pool.len() as u64) as usize].clone();
    match rng.below(6) {
        0 => {
            let mut k = k;
            k.push(0);
            k
        }
        1 => {
            let mut k = k;
            k.pop();
            k
        }
        2 => gen_key(rng),
        _ => k,
    }
}

/// Every start the differential test probes: edges, the pool, neighbours
/// of pool keys and random keys.
fn all_starts(rng: &mut SimRng, pool: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut set: BTreeSet<Vec<u8>> = [
        vec![],
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 9],
        vec![0xFF; 1024],
        vec![0xFF; 1025],
    ]
    .into_iter()
    .collect();
    for k in pool {
        set.insert(k.clone());
        let mut z = k.clone();
        z.push(0);
        set.insert(z);
        let mut f = k.clone();
        f.push(0xFF);
        set.insert(f);
        if let Some((_, init)) = k.split_last() {
            set.insert(init.to_vec());
        }
    }
    for _ in 0..6 {
        set.insert(gen_key(rng));
    }
    set.into_iter().collect()
}

// ---------------------------------------------------------------------------
// Acceptance 2: differential against a BTreeMap model
// ---------------------------------------------------------------------------

/// What the differential check drives: the real memtable, or a mutant for
/// the canary.
trait Under {
    fn add(&self, e: &Item);
    fn scan_from(&self, start: &[u8]) -> Box<dyn Iterator<Item = Item> + '_>;
}

impl Under for Arc<Memtable> {
    fn add(&self, e: &Item) {
        insert(self, e);
    }
    fn scan_from(&self, start: &[u8]) -> Box<dyn Iterator<Item = Item> + '_> {
        Box::new(Memtable::range(self, start))
    }
}

/// Model: every version, keyed in internal order by construction.
type Model = BTreeMap<(Vec<u8>, Reverse<Seq>), (Kind, Vec<u8>)>;

/// The model's raw range: every version of every user key `>= start`.
fn model_range(model: &Model, start: &[u8]) -> Vec<Item> {
    model
        .range((start.to_vec(), Reverse(Seq::MAX))..)
        .map(|((k, Reverse(s)), (kind, v))| (k.clone(), *s, *kind, v.clone()))
        .collect()
}

/// The model's visible state at `snapshot`, from a per-key version list
/// (independent of the internal-order model above).
fn model_visible(versions: &Versions, start: &[u8], snapshot: Seq, limit: usize) -> Pairs {
    let mut out = Vec::new();
    for (k, vs) in versions.range(start.to_vec()..) {
        if out.len() >= limit {
            break;
        }
        let newest = vs.iter().filter(|v| v.0 <= snapshot).max_by_key(|v| v.0);
        if let Some((_, Kind::Value, v)) = newest {
            out.push((k.clone(), v.clone()));
        }
    }
    out
}

/// One seeded differential run against `under`. `Err` names the first
/// mismatch; the seed is added by the caller.
fn check_differential(seed: u64, under: &dyn Under) -> Result<(), String> {
    let mut rng = SimRng::new(seed);
    let pool = key_pool(&mut rng);
    let n_ops = 50 + rng.below(600);
    let mut ops: Vec<Item> = Vec::new();
    let mut seq: Seq = 0;
    for _ in 0..n_ops {
        seq += 1 + rng.below(3);
        ops.push(gen_op(&mut rng, &pool, seq));
    }
    if rng.chance(1, 4) {
        // The newest version of a hot key at the largest seq.
        let mut e = gen_op(&mut rng, &pool, MAX_SEQ);
        e.0 = pool[0].clone();
        ops.push(e);
    }
    if rng.chance(1, 4) {
        // The memtable's contract allows any insert order.
        for i in (1..ops.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            ops.swap(i, j);
        }
    }

    let mut model = Model::new();
    let mut versions = Versions::new();
    for e in &ops {
        under.add(e);
        model.insert((e.0.clone(), Reverse(e.1)), (e.2, e.3.clone()));
        versions
            .entry(e.0.clone())
            .or_default()
            .push((e.1, e.2, e.3.clone()));
    }

    let mut snaps: BTreeSet<Seq> = [0, 1, 2, MAX_SEQ - 1, MAX_SEQ].into_iter().collect();
    for _ in 0..12 {
        let s = ops[rng.below(ops.len() as u64) as usize].1;
        snaps.insert(s);
        snaps.insert(s - 1);
        snaps.insert(s.saturating_add(1).min(MAX_SEQ));
        snaps.insert(rng.below(seq + 2));
    }

    for start in all_starts(&mut rng, &pool) {
        let ctx = format!("start {}", show(&start));
        let got: Vec<Item> = under.scan_from(&start).collect();
        let want = model_range(&model, &start);
        diff_items(&got, &want).map_err(|e| format!("{ctx}: raw range: {e}"))?;

        let n = rng.below(want.len() as u64 + 2) as usize;
        let head: Vec<Item> = under.scan_from(&start).take(n).collect();
        diff_items(&head, &want[..n.min(want.len())])
            .map_err(|e| format!("{ctx}: take({n}): {e}"))?;

        for &snap in &snaps {
            for limit in [usize::MAX, 1 + rng.below(8) as usize] {
                let have = visible(got.iter().cloned(), snap, limit);
                let want = model_visible(&versions, &start, snap, limit);
                diff_pairs(&have, &want)
                    .map_err(|e| format!("{ctx}: visible at {snap}, limit {limit}: {e}"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn differential_range_and_visibility_against_btreemap() {
    for_each_seed("differential_range", 32, |seed| {
        let m = mem();
        if let Err(e) = check_differential(seed, &m) {
            panic!("seed {seed}: {e}");
        }
    });
}

// ---------------------------------------------------------------------------
// Acceptance 6, first canary: no seq tie-break
// ---------------------------------------------------------------------------

/// A key ordered by user key alone: versions of one key compare equal.
#[derive(Debug)]
struct NoSeqKey {
    key: Vec<u8>,
    seq: Seq,
}

impl PartialEq for NoSeqKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for NoSeqKey {}
impl PartialOrd for NoSeqKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for NoSeqKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key.cmp(&other.key)
    }
}

/// A skiplist memtable whose comparator ignores the seq tie-break.
struct NoSeqTieBreak(SkipMap<NoSeqKey, (Kind, Vec<u8>)>);

impl Under for NoSeqTieBreak {
    fn add(&self, e: &Item) {
        self.0.insert(
            NoSeqKey {
                key: e.0.clone(),
                seq: e.1,
            },
            (e.2, e.3.clone()),
        );
    }
    fn scan_from(&self, start: &[u8]) -> Box<dyn Iterator<Item = Item> + '_> {
        let from = NoSeqKey {
            key: start.to_vec(),
            seq: MAX_SEQ,
        };
        Box::new(self.0.range(from..).map(|e| {
            let (kind, value) = e.value();
            (e.key().key.clone(), e.key().seq, *kind, value.clone())
        }))
    }
}

#[test]
fn canary_comparator_without_seq_tie_break_fails_the_differential() {
    let mut passed = Vec::new();
    for seed in 0..8 {
        let mutant = NoSeqTieBreak(SkipMap::new());
        if check_differential(seed, &mutant).is_ok() {
            passed.push(seed);
        }
    }
    assert!(
        passed.is_empty(),
        "the differential check accepted a comparator without the seq tie-break at seeds {passed:?}"
    );
}

// ---------------------------------------------------------------------------
// Acceptance 2, engine side: Db::scan_at over a memtable-resident store
// ---------------------------------------------------------------------------

/// Sizes large enough that nothing flushes: every scan reads the memtable.
fn roomy() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.table_bytes = 8 << 20;
        o.level_base_bytes = 64 << 20;
        o.sync_writes = false;
        o
    }
}

#[test]
fn db_scan_over_the_memtable_matches_the_model() {
    for_each_seed("db_scan_over_memtable", 8, |seed| {
        let mut rng = SimRng::new(seed ^ 0xDB5C_A11E);
        let fs = SimFs::new();
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), roomy())
            .unwrap_or_else(|e| panic!("seed {seed}: open: {e}"));
        let pool = key_pool(&mut rng);
        let mut live = State::new();
        let mut snaps: Vec<(Snapshot, State)> = Vec::new();
        let n_ops = 100 + rng.below(300);
        for _ in 0..n_ops {
            if rng.chance(1, 6) {
                let mut b = WriteBatch::new();
                for _ in 0..1 + rng.below(6) {
                    let k = pick_key(&mut rng, &pool);
                    if rng.chance(1, 4) {
                        b.delete(&k);
                        live.remove(&k);
                    } else {
                        let v = gen_value(&mut rng);
                        b.put(&k, &v);
                        live.insert(k, v);
                    }
                }
                db.write(&b, false)
                    .unwrap_or_else(|e| panic!("seed {seed}: write: {e}"));
            } else {
                let k = pick_key(&mut rng, &pool);
                if rng.chance(1, 4) {
                    db.delete(&k)
                        .unwrap_or_else(|e| panic!("seed {seed}: delete: {e}"));
                    live.remove(&k);
                } else {
                    let v = gen_value(&mut rng);
                    db.put(&k, &v)
                        .unwrap_or_else(|e| panic!("seed {seed}: put: {e}"));
                    live.insert(k, v);
                }
            }
            if rng.chance(1, 10) {
                snaps.push((db.snapshot(), live.clone()));
            }
        }
        snaps.push((db.snapshot(), live.clone()));

        let starts = all_starts(&mut rng, &pool);
        for (i, (snap, state)) in snaps.iter().enumerate() {
            for start in &starts {
                let end = match rng.below(3) {
                    0 => Some(gen_start(&mut rng, &pool)),
                    _ => None,
                };
                let limit = [1, 2, 50, usize::MAX][rng.below(4) as usize];
                let got = db
                    .scan_at(snap, start, end.as_deref(), limit)
                    .unwrap_or_else(|e| panic!("seed {seed}: scan_at: {e}"));
                let want: Pairs = state
                    .range(start.clone()..)
                    .take_while(|(k, _)| end.as_deref().is_none_or(|e| k.as_slice() < e))
                    .take(limit)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let want = if end.as_deref().is_some_and(|e| e <= start.as_slice()) {
                    Vec::new()
                } else {
                    want
                };
                if let Err(e) = diff_pairs(&got, &want) {
                    panic!(
                        "seed {seed}: snapshot #{i}, start {}, end {:?}, limit {limit}: {e}",
                        show(start),
                        end.as_deref().map(show)
                    );
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Acceptance 3: one writer, 4 readers, snapshot-exact scans
// ---------------------------------------------------------------------------

const CONC_OPS: Seq = 6000;
const CONC_READERS: usize = 4;

/// The keys the concurrent writer uses, sorted: the empty key, `0xFF` runs,
/// 1,024-byte keys that differ only in the last byte, and short keys.
fn conc_keys() -> Vec<Vec<u8>> {
    let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
    set.insert(vec![]);
    set.insert(vec![0x00]);
    for n in [1, 2, 3, 1024] {
        set.insert(vec![0xFF; n]);
    }
    for last in [0x00, 0x7F, 0x80, 0xFF] {
        let mut k = vec![b'L'; 1024];
        k[1023] = last;
        set.insert(k);
    }
    for i in 0..30u8 {
        set.insert(format!("key-{i:02}").into_bytes());
    }
    set.into_iter().collect()
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

/// The op the writer inserts at `seq`: key index, kind and a value whose
/// every byte depends on `seq`, so a torn or mixed-up entry shows.
fn conc_op(seed: u64, seq: Seq, n_keys: usize) -> (usize, Kind, Vec<u8>) {
    let h = mix(seed ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let idx = (h % n_keys as u64) as usize;
    if h >> 60 < 3 {
        return (idx, Kind::Tombstone, Vec::new());
    }
    let len = 8 + ((h >> 8) % 200) as usize;
    let mut v = seq.to_le_bytes().to_vec();
    v.extend((8..len).map(|j| (mix(seq ^ ((j as u64) << 40)) >> 7) as u8));
    (idx, Kind::Value, v)
}

/// Per key index, the seqs written to it, ascending.
fn conc_history(seed: u64, keys: &[Vec<u8>]) -> Vec<Vec<Seq>> {
    let mut h = vec![Vec::new(); keys.len()];
    for seq in 1..=CONC_OPS {
        h[conc_op(seed, seq, keys.len()).0].push(seq);
    }
    h
}

/// The model's scan at `snapshot` from `start`, at most `limit` pairs.
fn conc_model(
    seed: u64,
    keys: &[Vec<u8>],
    hist: &[Vec<Seq>],
    start: &[u8],
    snapshot: Seq,
    limit: usize,
) -> Pairs {
    let mut out = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if out.len() >= limit {
            break;
        }
        if k.as_slice() < start {
            continue;
        }
        let n = hist[i].partition_point(|&s| s <= snapshot);
        if n == 0 {
            continue;
        }
        let (_, kind, value) = conc_op(seed, hist[i][n - 1], keys.len());
        if kind == Kind::Value {
            out.push((k.clone(), value));
        }
    }
    out
}

/// What the writer and the readers share.
#[derive(Default)]
struct ConcSync {
    /// The last seq inserted; every seq up to it is in the memtable.
    published: AtomicU64,
    /// Set when the writer ends.
    done: AtomicBool,
    /// Readers that have started; the writer waits for all of them.
    ready: AtomicUsize,
    /// Scans that ran while the writer was still inserting.
    mid_write_scans: AtomicU64,
}

/// Sets the flag when dropped, so readers stop even if the writer panics.
struct DoneOnDrop<'a>(&'a AtomicBool);

impl Drop for DoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, AtomicOrdering::Release);
    }
}

fn conc_reader(
    seed: u64,
    id: usize,
    m: &Arc<Memtable>,
    keys: &[Vec<u8>],
    hist: &[Vec<Seq>],
    sync: &ConcSync,
) {
    let (published, done) = (&sync.published, &sync.done);
    sync.ready.fetch_add(1, AtomicOrdering::AcqRel);
    let mut rng = SimRng::new(mix(seed ^ ((id as u64 + 1) << 48)));
    let mut scans = 0u64;
    loop {
        // Read `done` first so the last round runs after the writer ended.
        let finished = done.load(AtomicOrdering::Acquire);
        let w = published.load(AtomicOrdering::Acquire);
        let snapshot = match rng.below(4) {
            0 => w,
            1 => 0,
            _ => rng.below(w + 1),
        };
        let mut start = keys[rng.below(keys.len() as u64) as usize].clone();
        match rng.below(4) {
            0 => start.push(0),
            1 => {
                start.pop();
            }
            _ => {}
        }
        let limit = match rng.below(16) {
            0 => usize::MAX,
            n => n as usize * 3,
        };
        let ctx = format!(
            "seed {seed} reader {id} scan {scans}: start {}, snapshot {snapshot} (published {w}), limit {limit}",
            show(&start)
        );

        let mut out: Pairs = Vec::new();
        let mut decided: Option<Vec<u8>> = None;
        let mut prev: Option<(Vec<u8>, Seq)> = None;
        for (key, seq, kind, value) in m.range(&start) {
            assert!(
                key.as_slice() >= start.as_slice(),
                "{ctx}: yielded {} below the start",
                show(&key)
            );
            if let Some((pk, ps)) = &prev {
                assert_eq!(
                    cmp_internal(pk, *ps, &key, seq),
                    Ordering::Less,
                    "{ctx}: ({}, {ps}) then ({}, {seq}) is not increasing",
                    show(pk),
                    show(&key)
                );
            }
            assert!(
                (1..=CONC_OPS).contains(&seq),
                "{ctx}: seq {seq} was never written"
            );
            let (idx, want_kind, want_value) = conc_op(seed, seq, keys.len());
            assert!(
                key == keys[idx] && kind == want_kind && value == want_value,
                "{ctx}: torn entry at seq {seq}: key {} kind {kind:?} {} B, want key {} kind {want_kind:?} {} B",
                show(&key),
                value.len(),
                show(&keys[idx]),
                want_value.len()
            );
            prev = Some((key.clone(), seq));
            if seq > snapshot || decided.as_deref() == Some(key.as_slice()) {
                continue;
            }
            if kind == Kind::Value {
                out.push((key.clone(), value));
            }
            decided = Some(key);
            if out.len() >= limit {
                break;
            }
        }
        let want = conc_model(seed, keys, hist, &start, snapshot, limit);
        if let Err(e) = diff_pairs(&out, &want) {
            panic!("{ctx}: scan differs from the model at the snapshot: {e}");
        }
        scans += 1;
        if w < CONC_OPS {
            sync.mid_write_scans.fetch_add(1, AtomicOrdering::Relaxed);
        }
        if finished {
            break;
        }
    }
}

#[test]
fn one_writer_and_four_readers_get_snapshot_exact_scans() {
    for_each_seed("concurrent_scans", 3, |seed| {
        let keys = conc_keys();
        let hist = conc_history(seed, &keys);
        let m = mem();
        let sync = ConcSync::default();
        thread::scope(|s| {
            s.spawn(|| {
                let _done = DoneOnDrop(&sync.done);
                // Start once every reader runs, and yield now and then, so
                // that scans overlap the inserts.
                while sync.ready.load(AtomicOrdering::Acquire) < CONC_READERS {
                    thread::yield_now();
                }
                for seq in 1..=CONC_OPS {
                    let (idx, kind, value) = conc_op(seed, seq, keys.len());
                    m.insert(&keys[idx], seq, kind, &value);
                    sync.published.store(seq, AtomicOrdering::Release);
                    if seq.is_multiple_of(32) {
                        thread::yield_now();
                    }
                }
            });
            for id in 0..CONC_READERS {
                let (m, keys, hist, sync) = (&m, &keys, &hist, &sync);
                s.spawn(move || conc_reader(seed, id, m, keys, hist, sync));
            }
        });
        // Not asserted (scheduling decides it); shown for diagnosis.
        eprintln!(
            "seed {seed}: {} scans ran while the writer was inserting",
            sync.mid_write_scans.load(AtomicOrdering::Relaxed)
        );
        // After the writer, a full scan is the whole history in order.
        let all: Vec<Item> = range(&m, b"");
        assert_eq!(
            all.len() as Seq,
            CONC_OPS,
            "seed {seed}: final range length"
        );
        let want = conc_model(seed, &keys, &hist, b"", CONC_OPS, usize::MAX);
        if let Err(e) = diff_pairs(&visible(all, CONC_OPS, usize::MAX), &want) {
            panic!("seed {seed}: final scan: {e}");
        }
    });
}
