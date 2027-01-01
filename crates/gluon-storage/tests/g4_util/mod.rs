//! Shared helpers of the tests that read a store through its block cache:
//! `g4_erase`, `g5_*`, `getcpu_*`, `getpath_*`, `staging_engine`, `wired_frames_*`.
//!
//! - [`Store`]: a store on `SimFs` holding one L0 table, built from
//!   [`Region`]s of keys (16 bytes, `prefix` then a zero-padded index) with
//!   a value length per index. It knows the frames of the table and the keys
//!   in each.
//! - [`Store::open`]: the store reopened over a [`LogFs`] (every table read
//!   logged), its table loaded and the log emptied, so the next reads are the
//!   reads of the operations that follow.
//! - [`assert_charge`]: the cache holds at most its capacity, and nothing
//!   without an entry.
//! - [`check_every_read`]: every key through `get`, `multi_get` in
//!   batches, and scans, against the model.

#![allow(dead_code)]

use std::sync::Arc;

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options};

use crate::g3c_util::{self, IoFs, LiveTable, Model, TableRead, show};

/// The file system that logs the reads of table files.
pub type LogFs = IoFs;

/// What a cached page is charged, and the unit of the cache sizes here.
pub const PAGE_COST: u64 = PAGE_CHARGE + ENTRY_OVERHEAD;

/// Bytes of a page.
pub const PS: u64 = 4096;

/// A long value: a frame holds two or three.
pub const LONG_LEN: usize = 1_500;
/// A short value.
pub const SHORT_LEN: usize = 100;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_G4_SEED` replays one seed; otherwise `0..GLUON_G4_SEEDS`
/// (default `default`). Every failure message names its seed.
pub fn g4_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_G4_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_G4_SEEDS").unwrap_or(default)).collect()
}

// ---------------------------------------------------------------------------
// Options

/// The options a fixture store is written with: one memtable holds it all
/// (one flush, one L0 table), no compaction.
pub fn build_opts() -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 48 << 20;
    o.max_imms = 1;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.block_cache_bytes = 0;
    o
}

/// The options a fixture store is read with: a block cache of `cache`
/// bytes, everything else as [`build_opts`].
pub fn read_opts(cache: u64) -> Options {
    let mut o = build_opts();
    o.block_cache_bytes = cache;
    o
}

// ---------------------------------------------------------------------------
// Fixtures

/// `n` keys `prefix` + index (16 bytes), the value length of index `i`
/// `len(i)`, deleted (a tombstone in the table) when `deleted(i)`.
#[derive(Clone, Copy)]
pub struct Region {
    pub prefix: &'static str,
    pub n: usize,
    pub len: fn(usize) -> usize,
    pub deleted: fn(usize) -> bool,
}

fn never(_: usize) -> bool {
    false
}

impl Region {
    pub fn new(prefix: &'static str, n: usize, len: fn(usize) -> usize) -> Region {
        Region {
            prefix,
            n,
            len,
            deleted: never,
        }
    }

    pub fn key(&self, i: usize) -> Vec<u8> {
        key(self.prefix, i)
    }
}

/// Key `i` of the region `prefix`: 16 bytes.
pub fn key(prefix: &str, i: usize) -> Vec<u8> {
    let w = 16 - prefix.len();
    let k = format!("{prefix}{i:0w$}");
    assert_eq!(k.len(), 16, "test bug: key length");
    k.into_bytes()
}

/// Every value long.
pub fn all_long(_: usize) -> usize {
    LONG_LEN
}

/// Every value short.
pub fn all_short(_: usize) -> usize {
    SHORT_LEN
}

/// Long and short values in turn.
pub fn alternating(i: usize) -> usize {
    if i.is_multiple_of(2) {
        LONG_LEN
    } else {
        SHORT_LEN
    }
}

/// Every fourth value of 700 bytes, the rest short.
pub fn quarter_long(i: usize) -> usize {
    if i.is_multiple_of(4) { 700 } else { SHORT_LEN }
}

/// A mix: 1,500 B, 700 B and 100 B, and an empty value now and then.
pub fn mixed(i: usize) -> usize {
    match i % 7 {
        0 | 3 => LONG_LEN,
        1 => 700,
        5 if i % 21 == 5 => 0,
        _ => SHORT_LEN,
    }
}

/// A store holding one L0 table.
pub struct Store {
    pub sim: SimFs,
    pub model: Model,
    /// Every key written, deleted ones included, in order.
    pub keys: Vec<Vec<u8>>,
    pub regions: Vec<Region>,
    pub live: LiveTable,
    /// The last key of each frame of the table.
    pub last: Vec<Vec<u8>>,
    /// The table's file name.
    pub file: String,
}

impl Store {
    /// Writes `regions` (in key order) into a fresh store, flushes them
    /// into one L0 table and closes it.
    pub fn build(ctx: &str, regions: &[Region]) -> Store {
        let sim = SimFs::new();
        let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), build_opts())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let mut model = Model::new();
        let mut keys = Vec::new();
        for r in regions {
            for i in 0..r.n {
                let k = r.key(i);
                let v = g3c_util::value(&k, 1, (r.len)(i));
                db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                if (r.deleted)(i) {
                    db.delete(&k)
                        .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
                } else {
                    model.insert(k.clone(), v);
                }
                keys.push(k);
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let shape = db.shape();
        assert_eq!(
            shape.tables.iter().sum::<usize>(),
            1,
            "{ctx}: test bug: the fixture is not one table: {shape:?}"
        );
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
        keys.sort();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let mut ts = g3c_util::assert_store(&fs, ctx);
        let live = ts.pop().expect("one table");
        let last = live.table.frames.iter();
        let last = last.map(|f| f.rows.last().unwrap().key.clone()).collect();
        let file = format!("{:016x}.gtb", live.meta.number);
        Store {
            sim,
            model,
            keys,
            regions: regions.to_vec(),
            live,
            last,
            file,
        }
    }

    /// The store reopened with `opts` over a [`LogFs`], its table loaded,
    /// the log empty.
    pub fn open(&self, opts: Options, ctx: &str) -> (Db, LogFs) {
        let log = LogFs::logging(Arc::new(self.sim.clone()));
        let db = Db::open(log.arc(), g3c_util::dir(), opts)
            .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{ctx}: load the table: {e}"));
        log.take_log();
        (db, log)
    }

    /// How many frames the table has.
    pub fn frames(&self) -> usize {
        self.last.len()
    }

    /// The keys (deleted ones included) of frame `o`.
    pub fn keys_of(&self, o: usize) -> &[Vec<u8>] {
        let end = |o: usize| self.keys.partition_point(|k| k <= &self.last[o]);
        &self.keys[o.checked_sub(1).map_or(0, end)..end(o)]
    }

    /// A live key of each frame whose keys all start with `prefix`, at most
    /// `max`. None of the values here passes the page of its frame, so a cold
    /// `get` of one reads one page.
    pub fn key_per_frame(&self, prefix: &str, max: usize) -> Vec<Vec<u8>> {
        let p = prefix.as_bytes();
        let frames = (0..self.frames()).map(|o| self.keys_of(o));
        frames
            .filter(|ks| ks.iter().all(|k| k.starts_with(p)))
            .filter_map(|ks| ks.iter().find(|k| self.model.contains_key(*k)))
            .take(max)
            .cloned()
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Reads

/// `get(key)` checked against the model; the reads it made.
pub fn get_logged(db: &Db, log: &LogFs, s: &Store, key: &[u8], ctx: &str) -> Vec<TableRead> {
    log.take_log();
    let got = db
        .get(key)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(key)));
    let want = s.model.get(key);
    assert!(
        got.as_ref() == want,
        "{ctx}: get {}: got {:?} B, want {:?} B",
        show(key),
        got.as_ref().map(Vec::len),
        want.map(Vec::len)
    );
    log.take_log()
}

// ---------------------------------------------------------------------------
// The cache's invariants

/// The cache's charge is at most its capacity, and there is one exactly while
/// there are entries.
pub fn assert_charge(db: &Db, capacity: u64, ctx: &str) {
    let (usage, entries) = (db.cache_usage(), db.cache_entries());
    assert!(
        usage <= capacity,
        "{ctx}: the cache holds {usage} B, past its capacity {capacity} B"
    );
    assert_eq!(
        usage > 0,
        entries > 0,
        "{ctx}: {usage} B, {entries} entries"
    );
}

// ---------------------------------------------------------------------------
// Every read

/// A small deterministic generator (xorshift), for workloads.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0043_C4C4_E5EE_D5ED | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// A key that is not in the store: `key` with a byte appended (between
/// two written keys), or keys of `FF` bytes past every key.
pub fn absent(key: &[u8], i: u64) -> Vec<u8> {
    match i % 3 {
        0 => {
            let mut k = key.to_vec();
            k.push(0);
            k
        }
        1 => vec![0xFF; 1 + (i % 16) as usize],
        _ => {
            let mut k = key.to_vec();
            k.truncate(15);
            k
        }
    }
}

/// Every read of the store `s` through `db`, against the model, in an
/// order drawn from `seed`: every key (deleted ones included) by `get`
/// in a shuffled order, absent keys, `multi_get` batches of up to 64 keys
/// (sorted and not), scans from random keys with limits 1, 7, 100 and
/// 1,000, and one full scan. The charge invariants hold after each step.
pub fn check_every_read(db: &Db, s: &Store, capacity: u64, seed: u64, ctx: &str) {
    let mut rng = Rng::new(seed);
    let n = s.keys.len();
    // get, every key, shuffled.
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let ks: Vec<Vec<u8>> = order.iter().map(|&i| s.keys[i].clone()).collect();
    g3c_util::check_gets(db, &s.model, &ks, &format!("{ctx}: seed {seed}: gets"));
    assert_charge(db, capacity, &format!("{ctx}: seed {seed}: after the gets"));
    // absent keys.
    let ab: Vec<Vec<u8>> = (0..64u64)
        .map(|i| absent(&s.keys[rng.below(n as u64) as usize], i))
        .filter(|k| !s.model.contains_key(k))
        .collect();
    g3c_util::check_gets(db, &s.model, &ab, &format!("{ctx}: seed {seed}: absent"));
    // multi_get batches.
    let mut at = 0usize;
    while at < n {
        let len = 1 + rng.below(64) as usize;
        let mut batch: Vec<Vec<u8>> = ks[at..(at + len).min(n)].to_vec();
        if rng.below(2) == 0 {
            batch.sort();
        }
        if rng.below(4) == 0 {
            batch.push(ab[rng.below(ab.len() as u64) as usize].clone());
        }
        g3c_util::check_multi_get(
            db,
            &s.model,
            &batch,
            &format!("{ctx}: seed {seed}: multi_get at {at}"),
        );
        at += len;
    }
    assert_charge(
        db,
        capacity,
        &format!("{ctx}: seed {seed}: after multi_get"),
    );
    // scans.
    for i in 0..48u64 {
        let start = s.keys[rng.below(n as u64) as usize].clone();
        let limit = [1usize, 7, 100, 1_000][(i % 4) as usize];
        g3c_util::check_scan(
            db,
            &s.model,
            &start,
            None,
            limit,
            &format!("{ctx}: seed {seed}: scan {i}"),
        );
    }
    g3c_util::check_scan(
        db,
        &s.model,
        b"",
        None,
        usize::MAX,
        &format!("{ctx}: seed {seed}: full scan"),
    );
    assert_charge(
        db,
        capacity,
        &format!("{ctx}: seed {seed}: after the scans"),
    );
}
