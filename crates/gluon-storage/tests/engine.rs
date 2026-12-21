//! Slice 005 (engine), criterion 1: engine semantics, against the public
//! `Db` API of `the design notes` §P5 and the protocols in
//! `the design notes`.
//!
//! Everything here goes through `Db` over `SimFs`; nothing touches the WAL,
//! table or manifest modules. The store layout of the slice file (`CURRENT`,
//! `*.gtb`) is used only by the open-failure tests, which damage files.
//!
//! - Unit tests: put, get, delete, batches with duplicate keys, seqs,
//!   `multi_get`, scan bounds and limits, snapshots across flushes and
//!   compactions, the compaction drop rules, reopen.
//! - A differential test against a `BTreeMap` model over seeded random ops,
//!   with small sizes so that flush, WAL rollover and compaction happen
//!   often. Seeds: `GLUON_ENGINE_SEEDS` (default 16) and
//!   `GLUON_ENGINE_SEED=n` to replay one. A failure names its seed.
//! - Open failures (missing `CURRENT`, a damaged table) delete nothing, and
//!   random damage to any file is an error, never a panic.
//! - Determinism: the same ops give the same bytes on disk.
//!
//! Readings of the spec these tests rely on (see the slice report):
//! - `scan(start, end, limit)`: `start` inclusive, `end` exclusive, `None`
//!   unbounded, at most `limit` pairs. `limit = 0` is not tested.
//! - `put` and `delete` return the seq of their op, like `write`.
//! - A fresh store assigns seq 1 first, and seqs continue from the last one
//!   after a clean reopen (Open step 5).
//! - `compact()` runs a compaction now, whether or not a trigger is reached.
//! - Dropping a `Db` over `SimFs` without a crash keeps every write that
//!   returned `Ok`: the WAL appends reached the file system.

use std::collections::BTreeMap;
use std::env;
use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::{MAX_VALUE_LEN, Seq};
use gluon_storage::{Db, Error, Options, Snapshot, WriteBatch};

/// The largest key `Db` accepts: 1 KiB (decision Q1, API-12; slice 033
/// makes it engine-wide). Written out rather than taken from
/// `key::MAX_KEY_LEN` so that these tests pin the limit.
const MAX_KEY_LEN: usize = 1024;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

const DIR: &str = "/db";

/// Small sizes, so that flush, WAL rollover and compaction happen often.
fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

/// Sizes large enough that nothing flushes on its own.
fn roomy() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 8 << 20;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 64 << 20;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o
    }
}

fn open_with(fs: &SimFs, opts: Options) -> Result<Db, Error> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts)
}

fn open(fs: &SimFs, opts: Options) -> Db {
    open_with(fs, opts).unwrap_or_else(|e| panic!("open: {e}"))
}

// ---------------------------------------------------------------------------
// Seeds

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_ENGINE_SEED") {
        return vec![s.trim().parse().expect("GLUON_ENGINE_SEED must be a u64")];
    }
    let n = env::var("GLUON_ENGINE_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_ENGINE_SEEDS must be a u64")
        })
        .unwrap_or(16);
    (0..n).collect()
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_ENGINE_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Model helpers

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// What `scan(start, end, limit)` must return over `m`.
fn model_scan(m: &Model, start: &[u8], end: Option<&[u8]>, limit: usize) -> Pairs {
    if end.is_some_and(|e| e <= start) {
        return Vec::new();
    }
    let hi = match end {
        Some(e) => Bound::Excluded(e),
        None => Bound::Unbounded,
    };
    m.range::<[u8], _>((Bound::Included(start), hi))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// A short description of how two scans differ.
fn diff(got: &Pairs, want: &Pairs) -> String {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!(
        "got {} pairs, want {}; the shorter is a prefix of the longer",
        got.len(),
        want.len()
    )
}

fn assert_pairs(got: &Pairs, want: &Pairs, ctx: &str) {
    if got != want {
        panic!("{ctx}: {}", diff(got, want));
    }
}

/// Full scan, a `get` of every key in `m` and in `extra`, and one
/// `multi_get` of them all, against `m`.
fn check(db: &Db, m: &Model, extra: &[Vec<u8>], ctx: &str) {
    let all = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_pairs(&all, &pairs(m), &format!("{ctx}: full scan"));
    let keys: Vec<&[u8]> = m
        .keys()
        .map(Vec::as_slice)
        .chain(extra.iter().map(Vec::as_slice))
        .collect();
    for k in &keys {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(got.as_ref(), m.get(*k), "{ctx}: get {}", show(k));
    }
    let got = db
        .multi_get(&keys)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    let want: Vec<Option<Vec<u8>>> = keys.iter().map(|k| m.get(*k).cloned()).collect();
    assert_eq!(got.len(), keys.len(), "{ctx}: multi_get result count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{ctx}: multi_get [{i}] {}", show(keys[i]));
    }
}

/// `get_at` and `scan_at` through `snap` against `m`.
fn check_at(db: &Db, snap: &Snapshot, m: &Model, extra: &[Vec<u8>], ctx: &str) {
    let all = db
        .scan_at(snap, b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan_at: {e}"));
    assert_pairs(&all, &pairs(m), &format!("{ctx}: full scan_at"));
    for k in m.keys().chain(extra.iter()) {
        let got = db
            .get_at(snap, k)
            .unwrap_or_else(|e| panic!("{ctx}: get_at {}: {e}", show(k)));
        assert_eq!(got.as_ref(), m.get(k), "{ctx}: get_at {}", show(k));
    }
}

/// Keys that stress ordering and bounds: empty, NUL bytes, prefixes of each
/// other, all-`FF` keys, a long key, and an ordinary run.
fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\x00\x00".to_vec(),
        b"a".to_vec(),
        b"a\x00".to_vec(),
        b"ab".to_vec(),
        b"\x7f\xff".to_vec(),
        b"\x80".to_vec(),
        b"\xff".to_vec(),
        b"\xff\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..36 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 300 + rng.below(700),
        _ => 1 + rng.below(40),
    };
    rand_bytes(rng, n)
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    // Half the picks come from a hot set, so keys are overwritten often.
    let n = if rng.chance(1, 2) { 10 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

/// A batch of 1 to 8 ops, with duplicate keys likely, and the model after it.
fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> (WriteBatch, Model) {
    let mut b = WriteBatch::new();
    let mut after = m.clone();
    for _ in 0..1 + rng.below(8) {
        let k = rand_key(rng, u);
        if rng.chance(7, 10) {
            let v = rand_value(rng);
            b.put(&k, &v);
            after.insert(k, v);
        } else {
            b.delete(&k);
            after.remove(&k);
        }
    }
    (b, after)
}

fn rand_bound(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    match rng.below(4) {
        0 => {
            let n = rng.below(4);
            rand_bytes(rng, n)
        }
        _ => {
            let mut k = rand_key(rng, u);
            if rng.chance(1, 3) {
                k.push(0);
            }
            k
        }
    }
}

// ---------------------------------------------------------------------------
// Basics

#[test]
fn db_is_send_and_sync() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Db>();
    // Also use it: a red stub must fail at run time, not only compile.
    let fs = SimFs::new();
    let db = open(&fs, small());
    std::thread::scope(|s| {
        s.spawn(|| db.get(b"k").unwrap());
    });
}

#[test]
fn fresh_store_is_empty_and_reopens_empty() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    check(&db, &Model::new(), &universe(), "fresh");
    let snap = db.snapshot();
    check_at(&db, &snap, &Model::new(), &universe(), "fresh snapshot");
    drop(snap);
    drop(db);
    let db = open(&fs, small());
    check(&db, &Model::new(), &universe(), "fresh, reopened");
    assert_eq!(db.multi_get(&[]).unwrap(), Vec::<Option<Vec<u8>>>::new());
}

#[test]
fn put_get_delete_and_overwrite() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let v = |s: &str| Some(s.as_bytes().to_vec());

    assert_eq!(db.get(b"k").unwrap(), None);
    db.put(b"k", b"v1").unwrap();
    assert_eq!(db.get(b"k").unwrap(), v("v1"));
    db.put(b"k", b"v2").unwrap();
    assert_eq!(db.get(b"k").unwrap(), v("v2"), "overwrite");
    db.delete(b"k").unwrap();
    assert_eq!(db.get(b"k").unwrap(), None, "deleted");
    db.delete(b"never-written").unwrap();
    assert_eq!(db.get(b"never-written").unwrap(), None);
    db.put(b"k", b"v3").unwrap();
    assert_eq!(db.get(b"k").unwrap(), v("v3"), "put after delete");

    // The same through a flush, a compaction and a reopen.
    db.flush().unwrap();
    assert_eq!(db.get(b"k").unwrap(), v("v3"), "after flush");
    db.delete(b"k").unwrap();
    assert_eq!(
        db.get(b"k").unwrap(),
        None,
        "tombstone in memtable over table"
    );
    db.flush().unwrap();
    assert_eq!(db.get(b"k").unwrap(), None, "tombstone in a newer table");
    db.compact().unwrap();
    assert_eq!(db.get(b"k").unwrap(), None, "after compaction");
    db.put(b"k", b"v4").unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    assert_eq!(db.get(b"k").unwrap(), v("v4"));
    drop(db);
    let db = open(&fs, small());
    assert_eq!(db.get(b"k").unwrap(), v("v4"), "after reopen");
    assert_eq!(db.get(b"never-written").unwrap(), None);
}

#[test]
fn empty_value_is_not_a_delete() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    db.put(b"e", b"").unwrap();
    assert_eq!(db.get(b"e").unwrap(), Some(Vec::new()));
    assert_eq!(
        db.scan(b"", None, usize::MAX).unwrap(),
        vec![(b"e".to_vec(), Vec::new())]
    );
    db.flush().unwrap();
    db.compact().unwrap();
    assert_eq!(db.get(b"e").unwrap(), Some(Vec::new()), "after compaction");
    drop(db);
    let db = open(&fs, small());
    assert_eq!(db.get(b"e").unwrap(), Some(Vec::new()), "after reopen");
}

/// Edge keys and values through every layer: memtable, L0, compacted
/// levels, and a reopen. Includes the empty key, all-`FF` keys, a key of
/// exactly `MAX_KEY_LEN` bytes, empty values and a value larger than a
/// block and a table.
#[test]
fn edge_keys_and_values_round_trip_through_every_layer() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut keys = universe();
    keys.push(vec![0xFF; 300]);
    keys.push(vec![0x80; 17]);
    keys.push(vec![b'k'; MAX_KEY_LEN]);
    keys.push(vec![0xFF; MAX_KEY_LEN]);
    let mut m = Model::new();
    for (i, k) in keys.iter().enumerate() {
        let v = match i % 4 {
            0 => Vec::new(),
            1 => vec![i as u8; 256 << 10],
            _ => format!("value-{i}").into_bytes(),
        };
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    let missing: Vec<Vec<u8>> = vec![
        b"\x00\x00\x00".to_vec(),
        b"a\x00\x00".to_vec(),
        vec![0xFF; 9],
        vec![b'k'; MAX_KEY_LEN - 1],
    ];
    check(&db, &m, &missing, "memtable");
    db.flush().unwrap();
    check(&db, &m, &missing, "after flush");
    db.compact().unwrap();
    check(&db, &m, &missing, "after compaction");
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &missing, "after reopen");
    for (i, k) in keys.iter().enumerate() {
        if i % 2 == 0 {
            db.delete(k).unwrap();
            m.remove(k);
        }
    }
    check(&db, &m, &keys, "after deletes");
    db.flush().unwrap();
    db.compact().unwrap();
    check(&db, &m, &keys, "after deletes, flush and compaction");
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &keys, "after deletes and reopen");
}

/// A key or value over its limit is `InvalidArgument`, the whole batch is
/// rejected, and the store stays writable (an invalid argument is not an
/// I/O error, so it does not poison).
#[test]
fn oversized_key_or_value_is_invalid_argument_and_does_not_poison() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    db.put(b"a", b"1").unwrap();

    let big_key = vec![7u8; MAX_KEY_LEN + 1];
    let r = db.put(&big_key, b"x");
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");

    let mut b = WriteBatch::new();
    b.put(b"b", b"in a bad batch").delete(&big_key);
    let r = db.write(&b, true);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
    assert_eq!(
        db.get(b"b").unwrap(),
        None,
        "a rejected batch is all-or-none"
    );

    let big_value = vec![0u8; MAX_VALUE_LEN + 1];
    let mut b = WriteBatch::new();
    b.put(b"c", &big_value);
    let r = db.write(&b, false);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");

    db.put(b"d", b"4").unwrap();
    db.flush().unwrap();
    let mut m = Model::new();
    m.insert(b"a".to_vec(), b"1".to_vec());
    m.insert(b"d".to_vec(), b"4".to_vec());
    check(
        &db,
        &m,
        &[b"b".to_vec(), b"c".to_vec()],
        "after rejected writes",
    );
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[b"b".to_vec(), b"c".to_vec()], "reopened");
}

/// Slice 033 (API-12, decision Q1; maintainer ruling 4): the 1 KiB key
/// limit is engine-wide. A 1,025-byte key is refused with
/// `InvalidArgument` by `put` and by `write` (alone, and beside a valid op,
/// synced or not), writes nothing, and does not poison; a 1,024-byte key
/// (all `FF`, and all `00`) is accepted by both and survives a flush and a
/// reopen. `key::MAX_KEY_LEN` and `wal::MAX_KEY_LEN` are the one limit.
#[test]
fn a_key_of_1025_bytes_is_refused_by_put_and_write() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    let mut refused = Vec::new();
    for fill in [0xFFu8, 0x00] {
        let over = vec![fill; MAX_KEY_LEN + 1];
        let r = db.put(&over, b"x");
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "put of a 1,025-byte {fill:02x} key: {r:?}"
        );
        for sync in [true, false] {
            let mut b = WriteBatch::new();
            b.put(&over, b"x");
            let r = db.write(&b, sync);
            assert!(
                matches!(r, Err(Error::InvalidArgument(_))),
                "write (sync {sync}) of a 1,025-byte {fill:02x} key: {r:?}"
            );
            let mut b = WriteBatch::new();
            b.put(b"ok", b"in a bad batch").delete(&over);
            let r = db.write(&b, sync);
            assert!(
                matches!(r, Err(Error::InvalidArgument(_))),
                "write (sync {sync}) of a valid put and a 1,025-byte {fill:02x} delete: {r:?}"
            );
        }
        refused.push(over);

        let at = vec![fill; MAX_KEY_LEN];
        db.put(&at, b"by put")
            .unwrap_or_else(|e| panic!("put of a 1,024-byte {fill:02x} key: {e}"));
        let mut at2 = at.clone();
        at2[MAX_KEY_LEN - 1] ^= 1;
        let mut b = WriteBatch::new();
        b.put(&at2, b"by write");
        db.write(&b, true)
            .unwrap_or_else(|e| panic!("write of a 1,024-byte key: {e}"));
        m.insert(at, b"by put".to_vec());
        m.insert(at2, b"by write".to_vec());
    }
    refused.push(b"ok".to_vec());
    check(&db, &m, &refused, "after the refusals");
    db.flush().unwrap();
    check(&db, &m, &refused, "after flush");
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &refused, "reopened");

    assert_eq!(gluon_storage::key::MAX_KEY_LEN, 1024, "key::MAX_KEY_LEN");
    assert_eq!(gluon_storage::wal::MAX_KEY_LEN, 1024, "wal::MAX_KEY_LEN");
}

/// Spec ambiguity: an empty batch is neither required to succeed nor to
/// fail. Either way it changes nothing and does not poison the store.
#[test]
fn empty_batch_changes_nothing_and_does_not_poison() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    db.put(b"a", b"1").unwrap();
    let r = db.write(&WriteBatch::new(), true);
    assert!(
        matches!(r, Ok(_) | Err(Error::InvalidArgument(_))),
        "empty batch: {r:?}"
    );
    db.put(b"b", b"2").unwrap();
    let mut m = Model::new();
    m.insert(b"a".to_vec(), b"1".to_vec());
    m.insert(b"b".to_vec(), b"2".to_vec());
    check(&db, &m, &[], "after an empty batch");
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[], "reopened");
}

/// Op `i` of a batch gets seq `s + i`, so the later op on a key wins: in
/// the memtable, in a table, after compaction and after reopen.
#[test]
fn batch_with_duplicate_keys_later_op_wins() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut b = WriteBatch::new();
    b.put(b"x", b"1")
        .put(b"x", b"2")
        .delete(b"y")
        .put(b"y", b"3")
        .put(b"z", b"4")
        .delete(b"z")
        .delete(b"w")
        .put(b"w", b"5")
        .put(b"w", b"6");
    db.write(&b, false).unwrap();
    let mut m = Model::new();
    m.insert(b"x".to_vec(), b"2".to_vec());
    m.insert(b"y".to_vec(), b"3".to_vec());
    m.insert(b"w".to_vec(), b"6".to_vec());
    let extra = [b"z".to_vec()];
    check(&db, &m, &extra, "memtable");
    db.flush().unwrap();
    check(&db, &m, &extra, "table");

    // A second batch over the same keys, synced, then compacted.
    let mut b = WriteBatch::new();
    b.delete(b"x").put(b"x", b"7").put(b"y", b"8").delete(b"y");
    db.write(&b, true).unwrap();
    m.insert(b"x".to_vec(), b"7".to_vec());
    m.remove(&b"y"[..]);
    check(&db, &m, &[b"y".to_vec(), b"z".to_vec()], "second batch");
    db.flush().unwrap();
    db.compact().unwrap();
    check(&db, &m, &[b"y".to_vec(), b"z".to_vec()], "compacted");
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[b"y".to_vec(), b"z".to_vec()], "reopened");
    // A batch replayed from the WAL keeps its order too.
    let mut b = WriteBatch::new();
    b.put(b"q", b"1").delete(b"q").put(b"q", b"2");
    db.write(&b, false).unwrap();
    m.insert(b"q".to_vec(), b"2".to_vec());
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[b"y".to_vec(), b"z".to_vec()], "replayed batch");
}

/// `write` returns the seq of the batch's last op; seqs are assigned
/// contiguously from 1 on a fresh store, and from the last one after a
/// clean reopen (Open step 5), across flushes and compactions.
#[test]
fn write_returns_seq_of_last_op_and_seqs_are_contiguous() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let batch = |n: usize| {
        let mut b = WriteBatch::new();
        for i in 0..n {
            b.put(format!("k{i}").as_bytes(), b"v");
        }
        b
    };
    let s1 = db.write(&batch(3), false).unwrap();
    assert_eq!(s1, 3, "a fresh store assigns seqs from 1");
    let s2 = db.put(b"p", b"v").unwrap();
    assert_eq!(s2, s1 + 1);
    let s3 = db.write(&batch(5), true).unwrap();
    assert_eq!(s3, s2 + 5);
    let s4 = db.delete(b"p").unwrap();
    assert_eq!(s4, s3 + 1);
    db.flush().unwrap();
    let s5 = db.put(b"p", b"w").unwrap();
    assert_eq!(s5, s4 + 1, "after flush");
    db.compact().unwrap();
    let s6 = db.write(&batch(2), false).unwrap();
    assert_eq!(s6, s5 + 2, "after compaction");
    drop(db);

    let db = open(&fs, small());
    let s7 = db.put(b"p", b"x").unwrap();
    assert_eq!(s7, s6 + 1, "after reopen: last_seq + 1");
    drop(db);
    let db = open(&fs, small());
    drop(db);
    let db = open(&fs, small());
    let s8 = db.put(b"p", b"y").unwrap();
    assert_eq!(s8, s7 + 1, "after two reopens with no writes");
    db.flush().unwrap();
    drop(db);
    let db = open(&fs, small());
    let s9 = db.write(&batch(4), false).unwrap();
    assert_eq!(s9, s8 + 4, "after flush and reopen");
}

// ---------------------------------------------------------------------------
// multi_get and scan

#[test]
fn multi_get_matches_get_across_sources() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    let u = universe();
    // Three generations: compacted, flushed, and in the memtable.
    for (generation, step) in [(0u8, 1usize), (1, 2), (2, 3)] {
        for (i, k) in u.iter().enumerate().step_by(step) {
            if (i + generation as usize).is_multiple_of(5) {
                db.delete(k).unwrap();
                m.remove(k);
            } else {
                let v = vec![generation; 1 + i % 7];
                db.put(k, &v).unwrap();
                m.insert(k.clone(), v);
            }
        }
        match generation {
            0 => {
                db.flush().unwrap();
                db.compact().unwrap();
            }
            1 => db.flush().unwrap(),
            _ => {}
        }
    }
    let mut keys: Vec<&[u8]> = u.iter().map(Vec::as_slice).collect();
    keys.push(b"missing");
    keys.push(&u[3]);
    keys.push(&u[3]);
    keys.push(b"");
    keys.reverse();
    let got = db.multi_get(&keys).unwrap();
    let one_by_one: Vec<_> = keys.iter().map(|k| db.get(k).unwrap()).collect();
    assert_eq!(got, one_by_one, "multi_get equals get, key by key");
    let want: Vec<_> = keys.iter().map(|k| m.get(*k).cloned()).collect();
    assert_eq!(got, want, "multi_get against the model");
    assert!(db.multi_get(&[]).unwrap().is_empty());
}

#[test]
fn scan_bounds_and_limit() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    fn put(db: &Db, m: &mut Model, k: &[u8], v: &[u8]) {
        db.put(k, v).unwrap();
        m.insert(k.to_vec(), v.to_vec());
    }
    for k in [&b"a"[..], b"b", b"c", b"d", b"e", b"\xff", b"\xff\xff", b""] {
        put(&db, &mut m, k, k);
    }
    db.flush().unwrap();
    put(&db, &mut m, b"d", b"d2");
    db.delete(b"c").unwrap();
    m.remove(&b"c"[..]);
    db.flush().unwrap();
    db.compact().unwrap();
    put(&db, &mut m, b"bb", b"bb");
    db.delete(b"e").unwrap();
    m.remove(&b"e"[..]);

    let scan = |s: &[u8], e: Option<&[u8]>, l: usize| db.scan(s, e, l).unwrap();
    let p = |items: &[(&[u8], &[u8])]| -> Pairs {
        items
            .iter()
            .map(|(k, v)| (k.to_vec(), v.to_vec()))
            .collect()
    };
    assert_eq!(scan(b"", None, usize::MAX), pairs(&m), "everything");
    assert_eq!(
        scan(b"b", Some(b"e"), usize::MAX),
        p(&[(b"b", b"b"), (b"bb", b"bb"), (b"d", b"d2")]),
        "start inclusive, end exclusive, tombstones skipped"
    );
    assert_eq!(
        scan(b"a\x00", Some(b"d"), usize::MAX),
        p(&[(b"b", b"b"), (b"bb", b"bb")]),
        "start between keys"
    );
    assert_eq!(scan(b"", None, 2), p(&[(b"", b""), (b"a", b"a")]), "limit");
    assert_eq!(scan(b"b", None, 1), p(&[(b"b", b"b")]), "limit 1");
    assert_eq!(
        scan(b"c", Some(b"d\x00"), usize::MAX),
        p(&[(b"d", b"d2")]),
        "deleted start key"
    );
    assert_eq!(
        scan(b"\xff", None, usize::MAX),
        p(&[(b"\xff", b"\xff"), (b"\xff\xff", b"\xff\xff")]),
        "FF keys"
    );
    assert_eq!(
        scan(b"\xff", Some(b"\xff\xff"), usize::MAX),
        p(&[(b"\xff", b"\xff")]),
        "FF end bound"
    );
    assert!(scan(b"d", Some(b"d"), usize::MAX).is_empty(), "empty range");
    assert!(
        scan(b"\xff\xff\x00", None, usize::MAX).is_empty(),
        "past the end"
    );
    let r = db.scan(b"z", Some(b"a"), usize::MAX);
    assert!(
        matches!(&r, Ok(v) if v.is_empty()) || matches!(r, Err(Error::InvalidArgument(_))),
        "start above end: {r:?}"
    );
}

// ---------------------------------------------------------------------------
// Snapshots

/// Snapshots see exactly the writes published before them, across later
/// writes, flushes, compactions, and other snapshots being dropped.
#[test]
fn snapshots_are_stable_across_writes_flushes_and_compactions() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let u = universe();
    let mut rng = SimRng::new(0x5EED_0005);
    let mut m = Model::new();
    let empty = db.snapshot();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    for round in 0..12 {
        for _ in 0..40 {
            let (b, after) = rand_batch(&mut rng, &u, &m);
            db.write(&b, rng.chance(1, 4)).unwrap();
            m = after;
        }
        snaps.push((db.snapshot(), m.clone()));
        match round % 4 {
            0 => db.flush().unwrap(),
            1 => db.compact().unwrap(),
            2 => {
                db.flush().unwrap();
                db.compact().unwrap();
            }
            _ => {
                // Drop the oldest-but-one snapshot; the rest stay pinned.
                if snaps.len() > 2 {
                    snaps.remove(1);
                }
            }
        }
        let ctx = format!("round {round}");
        check(&db, &m, &u, &ctx);
        check_at(
            &db,
            &empty,
            &Model::new(),
            &u,
            &format!("{ctx}: empty snapshot"),
        );
        for (i, (s, sm)) in snaps.iter().enumerate() {
            check_at(&db, s, sm, &u, &format!("{ctx}: snapshot {i}"));
        }
    }
    // Bounded scans through a snapshot.
    let (s, sm) = &snaps[snaps.len() / 2];
    for _ in 0..50 {
        let a = rand_bound(&mut rng, &u);
        let b = rand_bound(&mut rng, &u);
        let end = rng.chance(1, 2).then_some(b.as_slice());
        let limit = 1 + rng.below(10) as usize;
        let got = db.scan_at(s, &a, end, limit).unwrap();
        assert_pairs(&got, &model_scan(sm, &a, end, limit), "bounded scan_at");
    }
}

/// The drop rules: a shadowed version stays while a snapshot can see it,
/// and a tombstone hides older versions from newer reads while a snapshot
/// still sees what it deleted, however often the data is compacted.
#[test]
fn compaction_keeps_what_live_snapshots_see() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    db.put(b"k", b"v1").unwrap();
    let a = db.snapshot();
    db.put(b"k", b"v2").unwrap();
    let b = db.snapshot();
    db.delete(b"k").unwrap();
    let c = db.snapshot();
    let filler = |db: &Db, tag: u8| {
        for i in 0..200u32 {
            db.put(format!("f{i:04}").as_bytes(), &[tag; 24]).unwrap();
        }
    };
    let v = |s: &str| Some(s.as_bytes().to_vec());
    for round in 0..4u8 {
        filler(&db, round);
        db.flush().unwrap();
        db.compact().unwrap();
        let ctx = format!("round {round}");
        assert_eq!(db.get_at(&a, b"k").unwrap(), v("v1"), "{ctx}: snapshot a");
        assert_eq!(db.get_at(&b, b"k").unwrap(), v("v2"), "{ctx}: snapshot b");
        assert_eq!(db.get_at(&c, b"k").unwrap(), None, "{ctx}: snapshot c");
        assert_eq!(db.get(b"k").unwrap(), None, "{ctx}: latest");
        assert_eq!(
            db.scan_at(&a, b"k", Some(b"l"), 10).unwrap(),
            vec![(b"k".to_vec(), b"v1".to_vec())],
            "{ctx}: scan_at a"
        );
        assert!(db.scan(b"k", Some(b"l"), 10).unwrap().is_empty(), "{ctx}");
    }
    drop(a);
    filler(&db, 9);
    db.flush().unwrap();
    db.compact().unwrap();
    assert_eq!(db.get_at(&b, b"k").unwrap(), v("v2"), "b after a dropped");
    assert_eq!(db.get(b"k").unwrap(), None);
    drop(b);
    drop(c);
    db.compact().unwrap();
    assert_eq!(db.get(b"k").unwrap(), None, "no snapshot left");
    assert!(db.scan(b"k", Some(b"l"), 10).unwrap().is_empty());
    drop(db);
    let db = open(&fs, small());
    assert_eq!(db.get(b"k").unwrap(), None, "reopened");
}

/// E-B4: compaction outputs are cut at `table_bytes`, but one user key's
/// versions are never split across two outputs. Many snapshots each pin a
/// version of one hot key, with outputs far smaller than its versions.
#[test]
fn versions_of_one_key_survive_tiny_compaction_outputs() {
    let fs = SimFs::new();
    let opts = || {
        let mut o = small();
        o.memtable_bytes = 1024;
        o.table_bytes = 512;
        o.block_bytes = 128;
        o
    };
    let db = open(&fs, opts());
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    for v in 0..60u32 {
        let value = format!("hot-{v:03}-").repeat(10).into_bytes();
        db.put(b"hot", &value).unwrap();
        m.insert(b"hot".to_vec(), value);
        if v % 3 == 0 {
            let k = format!("hos{v:03}").into_bytes();
            db.put(&k, b"left").unwrap();
            m.insert(k, b"left".to_vec());
            let k = format!("hou{v:03}").into_bytes();
            db.put(&k, b"right").unwrap();
            m.insert(k, b"right".to_vec());
        }
        snaps.push((db.snapshot(), m.clone()));
        if v % 10 == 9 {
            db.flush().unwrap();
            db.compact().unwrap();
        }
    }
    db.flush().unwrap();
    for round in 0..3 {
        db.compact().unwrap();
        for (i, (s, sm)) in snaps.iter().enumerate() {
            let ctx = format!("round {round}, snapshot {i}");
            assert_eq!(
                db.get_at(s, b"hot").unwrap().as_ref(),
                sm.get(&b"hot"[..]),
                "{ctx}"
            );
            check_at(&db, s, sm, &[], &ctx);
        }
    }
    check(&db, &m, &[], "latest");
}

// ---------------------------------------------------------------------------
// Reopen

#[test]
fn reopen_preserves_memtable_tables_and_deletes() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    for i in 0..300u32 {
        let k = format!("k{:03}", i % 120).into_bytes();
        if i % 7 == 3 {
            db.delete(&k).unwrap();
            m.remove(&k);
        } else {
            let v = format!("v{i}").into_bytes();
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        if i == 150 {
            db.flush().unwrap();
            db.compact().unwrap();
        }
    }
    // The tail of the writes is only in the WAL and the memtable.
    db.put(b"last", b"unflushed").unwrap();
    m.insert(b"last".to_vec(), b"unflushed".to_vec());
    check(&db, &m, &[], "before reopen");
    drop(db);
    for i in 0..3 {
        let db = open(&fs, small());
        check(&db, &m, &[], &format!("reopen {i}"));
    }
    let db = open(&fs, small());
    db.flush().unwrap();
    db.compact().unwrap();
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[], "after flush, compaction and reopen");
}

/// Reopening with other sizes reads the same store.
#[test]
fn reopen_with_different_options() {
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    for i in 0..400u32 {
        let k = format!("k{:04}", (i * 37) % 400).into_bytes();
        let v = format!("v{i}").into_bytes();
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    drop(db);
    let db = open(&fs, roomy());
    check(&db, &m, &[], "roomy");
    db.put(b"x", b"1").unwrap();
    m.insert(b"x".to_vec(), b"1".to_vec());
    drop(db);
    let db = open(&fs, small());
    check(&db, &m, &[], "small again");
}

// ---------------------------------------------------------------------------
// Differential

/// Seeded random ops against a `BTreeMap`, with snapshots and reopens.
#[test]
fn differential_against_btreemap() {
    for_each_seed("differential_against_btreemap", differential);
}

fn differential(seed: u64) {
    let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1FF);
    let u = universe();
    let fs = SimFs::new();
    let mut db = Some(open(&fs, small()));
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    let mut last_seq: Seq = 0;
    for step in 0..500 {
        let ctx = format!("step {step}");
        let d = db.as_ref().unwrap();
        match rng.below(100) {
            0..=39 => {
                let (b, after) = rand_batch(&mut rng, &u, &m);
                let s = d
                    .write(&b, rng.chance(1, 4))
                    .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
                assert_eq!(s, last_seq + u64::from(b.len()), "{ctx}: seq");
                last_seq = s;
                m = after;
            }
            40..=49 => {
                let k = rand_key(&mut rng, &u);
                let v = rand_value(&mut rng);
                let s = d.put(&k, &v).unwrap();
                assert_eq!(s, last_seq + 1, "{ctx}: put seq");
                last_seq = s;
                m.insert(k, v);
            }
            50..=54 => {
                let k = rand_key(&mut rng, &u);
                let s = d.delete(&k).unwrap();
                assert_eq!(s, last_seq + 1, "{ctx}: delete seq");
                last_seq = s;
                m.remove(&k);
            }
            55..=58 => d.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            59..=61 => d
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            62 => d
                .sync_wal()
                .unwrap_or_else(|e| panic!("{ctx}: sync_wal: {e}")),
            63..=64 => {
                snaps.clear();
                drop(db.take());
                db = Some(open(&fs, small()));
            }
            65..=69 => {
                if snaps.len() < 4 {
                    snaps.push((d.snapshot(), m.clone()));
                }
            }
            70..=72 => {
                if !snaps.is_empty() {
                    snaps.remove(rng.below(snaps.len() as u64) as usize);
                }
            }
            73..=79 => {
                if !snaps.is_empty() {
                    let (s, sm) = &snaps[rng.below(snaps.len() as u64) as usize];
                    let k = rand_key(&mut rng, &u);
                    assert_eq!(
                        d.get_at(s, &k).unwrap().as_ref(),
                        sm.get(&k),
                        "{ctx}: get_at {}",
                        show(&k)
                    );
                    let a = rand_bound(&mut rng, &u);
                    let b = rand_bound(&mut rng, &u);
                    let end = rng.chance(1, 2).then_some(b.as_slice());
                    let limit = 1 + rng.below(20) as usize;
                    let got = d.scan_at(s, &a, end, limit).unwrap();
                    assert_pairs(&got, &model_scan(sm, &a, end, limit), &ctx);
                }
            }
            80..=89 => {
                let k = rand_key(&mut rng, &u);
                assert_eq!(
                    d.get(&k).unwrap().as_ref(),
                    m.get(&k),
                    "{ctx}: get {}",
                    show(&k)
                );
                let keys: Vec<Vec<u8>> =
                    (0..rng.below(8)).map(|_| rand_key(&mut rng, &u)).collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let want: Vec<_> = keys.iter().map(|k| m.get(k).cloned()).collect();
                assert_eq!(d.multi_get(&refs).unwrap(), want, "{ctx}: multi_get");
            }
            _ => {
                let a = rand_bound(&mut rng, &u);
                let b = rand_bound(&mut rng, &u);
                let end = rng.chance(1, 2).then_some(b.as_slice());
                let limit = if rng.chance(1, 4) {
                    usize::MAX
                } else {
                    1 + rng.below(20) as usize
                };
                let got = d.scan(&a, end, limit).unwrap();
                assert_pairs(&got, &model_scan(&m, &a, end, limit), &ctx);
            }
        }
    }
    let d = db.as_ref().unwrap();
    check(d, &m, &u, "end");
    for (i, (s, sm)) in snaps.iter().enumerate() {
        check_at(d, s, sm, &u, &format!("end: snapshot {i}"));
    }
    snaps.clear();
    drop(db);
    let d = open(&fs, small());
    check(&d, &m, &u, "end, reopened");
}

// ---------------------------------------------------------------------------
// Concurrency

/// `Db` is shared by reference across threads. Readers run while one writer
/// commits batches that set `a` and `b` together, with flushes and
/// compactions inline: every snapshot sees `a == b`, and a reader never sees
/// the counter go back. The assertions hold under any interleaving.
#[test]
fn concurrent_readers_see_whole_batches_in_order() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let fs = SimFs::new();
    let db = open(&fs, small());
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let _done = SetOnDrop(&done);
            for i in 0..1500u32 {
                let v = i.to_be_bytes();
                let mut b = WriteBatch::new();
                b.put(b"a", &v)
                    .put(format!("f{:02}", i % 50).as_bytes(), &[0; 40])
                    .put(b"b", &v);
                db.write(&b, false).unwrap();
                if i % 300 == 299 {
                    db.compact().unwrap();
                }
            }
        });
        for _ in 0..3 {
            s.spawn(|| {
                let mut last = None;
                while !done.load(Ordering::Acquire) {
                    let snap = db.snapshot();
                    let a = db.get_at(&snap, b"a").unwrap();
                    let b = db.get_at(&snap, b"b").unwrap();
                    assert_eq!(a, b, "a batch is visible whole");
                    assert!(a >= last, "visible seqs never go back");
                    last = a;
                    let both = db.scan(b"a", Some(b"c"), 10).unwrap();
                    assert_eq!(both.len() % 2, 0);
                    if both.len() == 2 {
                        assert_eq!(both[0].1, both[1].1, "scan sees a batch whole");
                    }
                }
            });
        }
    });
    assert_eq!(db.get(b"a").unwrap(), Some(1499u32.to_be_bytes().to_vec()));
}

// ---------------------------------------------------------------------------
// Determinism

fn tree(fs: &SimFs, dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for name in fs.list(&d).unwrap() {
            let p = d.join(&name);
            if fs.list(&p).is_ok() {
                todo.push(p);
            } else {
                out.insert(p.clone(), fs.read_all(&p).unwrap());
            }
        }
    }
    out
}

fn scripted_run(seed: u64) -> SimFs {
    let mut rng = SimRng::new(seed);
    let u = universe();
    let fs = SimFs::new();
    let mut db = open(&fs, small());
    let mut m = Model::new();
    for i in 0..400 {
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, rng.chance(1, 3)).unwrap();
        m = after;
        match i % 97 {
            40 => db.flush().unwrap(),
            70 => db.compact().unwrap(),
            90 => {
                drop(db);
                db = open(&fs, small());
            }
            _ => {}
        }
    }
    drop(db);
    fs
}

/// Under `SimFs` the engine is deterministic (no clock, no ambient
/// randomness, no map iteration order in formats): the same ops give the
/// same files with the same bytes. This is what makes crash seeds
/// replayable.
#[test]
fn same_ops_give_the_same_bytes() {
    let a = tree(&scripted_run(7), Path::new(DIR));
    let b = tree(&scripted_run(7), Path::new(DIR));
    assert!(!a.is_empty());
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        b.keys().collect::<Vec<_>>(),
        "file names"
    );
    for (p, bytes) in &a {
        assert!(
            b[p] == *bytes,
            "{} differs between two identical runs",
            p.display()
        );
    }
}

// ---------------------------------------------------------------------------
// Open failures and damage

/// A store with tables, a compacted level and a WAL tail, closed and opened
/// once more so that every table file present is referenced (Open step 9
/// deletes orphans).
fn built_store(seed: u64) -> (SimFs, Model) {
    let mut rng = SimRng::new(seed);
    let u = universe();
    let fs = SimFs::new();
    let db = open(&fs, small());
    let mut m = Model::new();
    for i in 0..300 {
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, i % 10 == 0).unwrap();
        m = after;
        if i == 150 {
            db.flush().unwrap();
            db.compact().unwrap();
        }
    }
    db.flush().unwrap();
    for i in 0..20 {
        let k = format!("tail{i}").into_bytes();
        db.put(&k, b"wal").unwrap();
        m.insert(k, b"wal".to_vec());
    }
    drop(db);
    drop(open(&fs, small()));
    (fs, m)
}

/// An independent copy of `fs` (a process-crash image keeps everything).
fn copy(fs: &SimFs) -> SimFs {
    fs.crash(CrashKind::Process, &mut SimRng::new(0))
}

/// Replaces the file at `p` with `bytes`, durably.
fn rewrite(fs: &SimFs, p: &Path, bytes: &[u8]) {
    fs.remove(p).unwrap();
    let mut f = fs.create(p).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    fs.sync_dir(p.parent().unwrap()).unwrap();
}

/// Open step 2: no `CURRENT` in a non-empty directory is `Corruption`, and
/// a failed open deletes nothing.
#[test]
fn missing_current_is_corruption_and_deletes_nothing() {
    let (fs, _) = built_store(11);
    let fs = copy(&fs);
    let current = Path::new(DIR).join("CURRENT");
    assert!(fs.exists(&current), "the store layout has {DIR}/CURRENT");
    fs.remove(&current).unwrap();
    fs.sync_dir(Path::new(DIR)).unwrap();
    let before = tree(&fs, Path::new(DIR));
    let r = open_with(&fs, small());
    assert!(matches!(r, Err(Error::Corruption(_))), "{:?}", r.err());
    assert!(
        tree(&fs, Path::new(DIR)) == before,
        "a failed open deleted or changed files"
    );
}

/// Names directly in `dir` (files and subdirectories), or empty if `dir`
/// does not exist.
fn names(fs: &SimFs, dir: &Path) -> Vec<String> {
    fs.list(dir).unwrap_or_default()
}

/// Reading 7 (maintainer readings in the slice file): a store whose first
/// open never completed is new. Power is cut at every op index of the first
/// open of a fresh store, and the image is a power loss, a process crash,
/// or a process crash then a power loss. Each reopens empty and writable,
/// and no leftover of the cut open (`MANIFEST-*`, `CURRENT.tmp`, a `wal/`
/// segment) remains.
#[test]
fn cut_first_open_reopens_as_a_new_store() {
    let dir = Path::new(DIR);
    let wal = dir.join("wal");
    // How many fs operations a complete first open takes.
    let probe = SimFs::new();
    drop(open(&probe, small()));
    let ops = probe.mutating_ops();
    assert!(ops > 0, "a first open writes something");

    let mut images = 0;
    for n in 0..ops {
        for (kind, variants) in [
            ("power loss", 4u64),
            ("process", 1),
            ("process then power loss", 4),
        ] {
            for v in 0..variants {
                let ctx = format!("cut after {n} of {ops} ops, {kind} #{v}");
                let fs = SimFs::new();
                fs.cut_power_after(n);
                let r = catch_unwind(AssertUnwindSafe(|| open_with(&fs, small())));
                assert!(r.is_ok(), "{ctx}: the cut open panicked");
                drop(r);
                assert!(fs.is_powered_off(), "{ctx}: the open did not reach the cut");
                let mut rng = SimRng::new(n * 1000 + v);
                let img = match kind {
                    "power loss" => fs.crash(CrashKind::PowerLoss, &mut rng),
                    "process" => fs.crash(CrashKind::Process, &mut rng),
                    _ => fs
                        .crash(CrashKind::Process, &mut rng)
                        .crash(CrashKind::PowerLoss, &mut rng),
                };
                images += 1;
                let had_current = img.exists(&dir.join("CURRENT"));

                let db = open_with(&img, small())
                    .unwrap_or_else(|e| panic!("{ctx}: reopen failed: {e}"));
                check(&db, &Model::new(), &universe(), &format!("{ctx}: empty"));

                // No leftovers: one manifest, no CURRENT.tmp, no seal file,
                // and for a new store (no CURRENT survived) only the WAL
                // segment this open created. `Fs::create` refuses an
                // existing name, so a segment that kept its name was
                // deleted and created again.
                let top = names(&img, dir);
                let manifests = top.iter().filter(|f| f.starts_with("MANIFEST-")).count();
                assert_eq!(manifests, 1, "{ctx}: manifests after reopen: {top:?}");
                assert!(
                    !top.iter().any(|f| f == "CURRENT.tmp"),
                    "{ctx}: CURRENT.tmp left: {top:?}"
                );
                assert!(
                    top.iter().all(|f| f == "CURRENT"
                        || f == "RESERVE"
                        || f == "wal"
                        || f.starts_with("MANIFEST-")),
                    "{ctx}: unexpected files after reopen: {top:?}"
                );
                let segs = names(&img, &wal);
                assert!(
                    segs.iter().all(|f| f.ends_with(".log")),
                    "{ctx}: stray files in wal/: {segs:?}"
                );
                if !had_current {
                    assert_eq!(
                        segs.len(),
                        1,
                        "{ctx}: a new store keeps only its own WAL segment: {segs:?}"
                    );
                }

                // Writable, and the write is durable.
                db.put(b"k", b"v")
                    .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                db.sync_wal()
                    .unwrap_or_else(|e| panic!("{ctx}: sync_wal: {e}"));
                let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
                drop(db);
                let db = open_with(&img2, small())
                    .unwrap_or_else(|e| panic!("{ctx}: open after a power loss: {e}"));
                let mut m = Model::new();
                m.insert(b"k".to_vec(), b"v".to_vec());
                check(
                    &db,
                    &m,
                    &[],
                    &format!("{ctx}: synced write after a power loss"),
                );
            }
        }
    }
    assert!(images > 0);
}

/// Open step 3: a table the version references that is missing or fails
/// its footer check fails the open, and nothing is deleted.
#[test]
fn missing_or_damaged_table_fails_open_and_deletes_nothing() {
    let (fs, _) = built_store(12);
    let tables: Vec<PathBuf> = tree(&fs, Path::new(DIR))
        .into_keys()
        .filter(|p| p.extension().is_some_and(|e| e == "gtb"))
        .collect();
    assert!(!tables.is_empty(), "the store has *.gtb tables");
    for t in &tables {
        for damage in ["truncate", "flip last byte", "remove"] {
            let img = copy(&fs);
            let bytes = img.read_all(t).unwrap();
            match damage {
                "truncate" => rewrite(&img, t, &bytes[..bytes.len() - 1]),
                "flip last byte" => {
                    let mut b = bytes.clone();
                    *b.last_mut().unwrap() ^= 0x01;
                    rewrite(&img, t, &b);
                }
                _ => {
                    img.remove(t).unwrap();
                    img.sync_dir(Path::new(DIR)).unwrap();
                }
            }
            let before = tree(&img, Path::new(DIR));
            let r = open_with(&img, small());
            assert!(r.is_err(), "{damage} {}: open succeeded", t.display());
            assert!(
                tree(&img, Path::new(DIR)) == before,
                "{damage} {}: a failed open deleted or changed files",
                t.display()
            );
        }
    }
}

/// A flipped byte or a truncation anywhere in any file of the store: open
/// and reads return `Ok` or `Err`, never panic.
#[test]
fn random_damage_is_an_error_never_a_panic() {
    // Each seed opens the store once per damaged copy; a few seeds suffice.
    let seeds: Vec<u64> = seeds().into_iter().take(4).collect();
    for seed in seeds {
        damage_one_seed(seed);
    }
}

fn damage_one_seed(seed: u64) {
    {
        let (fs, _) = built_store(1000 + seed);
        let mut rng = SimRng::new(seed ^ 0xDA4A6E);
        let files: Vec<(PathBuf, Vec<u8>)> = tree(&fs, Path::new(DIR)).into_iter().collect();
        let u = universe();
        for (p, bytes) in &files {
            if bytes.is_empty() {
                continue;
            }
            for trial in 0..2 {
                let img = copy(&fs);
                let mut b = bytes.clone();
                let what = if trial % 2 == 0 {
                    let i = rng.below(b.len() as u64) as usize;
                    b[i] ^= 1 << rng.below(8);
                    format!("flip at {i}")
                } else {
                    let n = rng.below(b.len() as u64) as usize;
                    b.truncate(n);
                    format!("truncate to {n}")
                };
                rewrite(&img, p, &b);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    if let Ok(db) = open_with(&img, small()) {
                        let _ = db.scan(b"", None, usize::MAX);
                        let refs: Vec<&[u8]> = u.iter().map(Vec::as_slice).collect();
                        let _ = db.multi_get(&refs);
                        for k in &u {
                            let _ = db.get(k);
                        }
                        let _ = db.put(b"after-damage", b"x");
                        let _ = db.flush();
                        let _ = db.compact();
                    }
                }));
                if let Err(e) = r {
                    panic!(
                        "seed {seed} (replay with GLUON_ENGINE_SEED={seed}): {} {what}: panicked: {}",
                        p.display(),
                        panic_text(&*e)
                    );
                }
            }
        }
    }
}
