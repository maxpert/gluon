//! Slice 043 (G4, cache classes and admission): shared helpers for
//! `tests/g4_*.rs`. Public API only, and none of the `Options` fields the
//! slice adds, so every target that includes this module compiles on
//! `main` (only `g4_share.rs` names `Options::key_page_share`; since slice
//! 061, `g4_erase.rs`, `g4_full.rs` and `g4_scan_hot.rs` set it to 100).
//!
//! - [`Store`]: a store on `SimFs` holding one L0 table, built from
//!   [`Region`]s of keys (16 bytes, `prefix` then a zero-padded index) with
//!   a value length per index, at the default `C` = 512: 1,500-byte values
//!   are run values (groups with runs), 100-byte values are inline. It
//!   knows the table's geometry (`g3d_util::Geometry`), each key's group,
//!   and the run pages a key's value lies on ([`Store::needed`]).
//! - [`Store::open`]: the store reopened over a `g3d_util::LogFs` (every
//!   table read logged), its table loaded (`Db::check_table_cache`) and the
//!   log emptied, so the next reads are the reads of the operations that
//!   follow.
//! - [`assert_charge`]: the cache's charge and capacity invariants
//!   (`cache_*` tests): the charge is at most the capacity, and equals the
//!   resident pages times `PAGE_CHARGE + ENTRY_OVERHEAD`.
//! - [`check_every_read`]: every key through `get`, `multi_get` in
//!   batches, and scans, against the model.
//!
//! Every engine cache is `Options::block_cache_bytes` bytes; its shard
//! count comes from `cache::shard_count`, which these tests do not need:
//! the budgets they assert hold per shard as well as in total.

#![allow(dead_code)]

use std::sync::Arc;

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{PAGE_SIZE, PageCache, ValueLoc};
use gluon_storage::{Db, Options};

use crate::g3c_util::{self, LiveTable, Model, show};
use crate::g3d_util::{Geometry, LogFs, Read, table_file};

/// What one cached page is charged: its page and its entry.
pub const PAGE_COST: u64 = PAGE_CHARGE + ENTRY_OVERHEAD;

/// Bytes of a page.
pub const PS: u64 = PAGE_SIZE as u64;

/// A run value at `C` = 512 (the "1.5 KB" of the slice).
pub const RUN_LEN: usize = 1_500;
/// An inline value at `C` = 512.
pub const INLINE_LEN: usize = 100;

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
    let mut o = Options::legacy_runs();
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

/// Every value a run value.
pub fn all_run(_: usize) -> usize {
    RUN_LEN
}

/// Every value inline.
pub fn all_inline(_: usize) -> usize {
    INLINE_LEN
}

/// Even indexes a run value, odd ones inline: every group has a run, and
/// the odd keys are answered from the key page alone.
pub fn alternating(i: usize) -> usize {
    if i.is_multiple_of(2) {
        RUN_LEN
    } else {
        INLINE_LEN
    }
}

/// Every fourth value a run value of 700 bytes, the rest inline (the
/// `e-runs` shape of slice 041: groups of a key page and about two run
/// pages, so key pages are about a third of the pages).
pub fn quarter_runs(i: usize) -> usize {
    if i.is_multiple_of(4) { 700 } else { INLINE_LEN }
}

/// A mix: 1,500 B, 700 B (both run values; 1,500 B values often straddle
/// two run pages) and 100 B inline, and an empty value now and then.
pub fn mixed(i: usize) -> usize {
    match i % 7 {
        0 | 3 => RUN_LEN,
        1 => 700,
        5 if i % 21 == 5 => 0,
        _ => INLINE_LEN,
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
    pub geo: Geometry,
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
        let mut ts = g3c_util::assert_store_v2(&fs, ctx);
        let live = ts.pop().expect("one table");
        let geo = Geometry::of(&live.table);
        let file = table_file(live.meta.number);
        Store {
            sim,
            model,
            keys,
            regions: regions.to_vec(),
            live,
            geo,
            file,
        }
    }

    /// The store reopened with `opts` over a [`LogFs`], its table loaded,
    /// the log empty.
    pub fn open(&self, opts: Options, ctx: &str) -> (Db, LogFs) {
        let log = LogFs::over(Arc::new(self.sim.clone()));
        let db = Db::open(log.arc(), g3c_util::dir(), opts)
            .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{ctx}: load the table: {e}"));
        log.take();
        (db, log)
    }

    /// The group (key page ordinal) that holds `key`.
    pub fn group(&self, key: &[u8]) -> u32 {
        self.geo
            .seek_group(key)
            .unwrap_or_else(|| panic!("test bug: {} past the table", show(key)))
    }

    /// Group `o`'s key page.
    pub fn key_page(&self, o: u32) -> u32 {
        self.geo.page[o as usize]
    }

    /// Group `o`'s run pages.
    pub fn run_pages(&self, o: u32) -> u64 {
        self.geo.len[o as usize] - 1
    }

    /// The groups whose every key has `prefix`.
    pub fn groups_of(&self, prefix: &str) -> Vec<u32> {
        let p = prefix.as_bytes();
        let mut out = Vec::new();
        for o in 0..self.geo.groups() {
            let last_ok = self.geo.last[o as usize].0.starts_with(p);
            let first_ok = if o == 0 {
                self.keys.first().is_some_and(|k| k.starts_with(p))
            } else {
                // The group after a group of another prefix starts with
                // the key after that group's last key.
                let prev = &self.geo.last[o as usize - 1].0;
                let next = self.keys.partition_point(|k| k <= prev);
                self.keys.get(next).is_some_and(|k| k.starts_with(p))
            };
            if first_ok && last_ok {
                out.push(o);
            }
        }
        out
    }

    /// The keys (deleted ones included) of group `o`.
    pub fn keys_of(&self, o: u32) -> Vec<Vec<u8>> {
        let lo = if o == 0 {
            0
        } else {
            let prev = &self.geo.last[o as usize - 1].0;
            self.keys.partition_point(|k| k <= prev)
        };
        let last = &self.geo.last[o as usize].0;
        let hi = self.keys.partition_point(|k| k <= last);
        self.keys[lo..hi].to_vec()
    }

    /// The logical pages of the run that `key`'s visible value lies on
    /// (empty for an inline value or a tombstone), from the table itself
    /// (`Table2::get` through a private cache).
    pub fn needed(&self, key: &[u8]) -> Vec<u32> {
        let mut c = PageCache::new();
        let f = self
            .live
            .table
            .get(key, MAX_SEQ, &mut c)
            .unwrap_or_else(|e| panic!("test bug: Table2::get {}: {e}", show(key)))
            .unwrap_or_else(|| panic!("test bug: {} is not in the table", show(key)));
        match f.value {
            ValueLoc::Run { start, end } => {
                let first = f.group.page + 1 + start / PAGE_SIZE as u32;
                let last = f.group.page + 1 + (end - 1) / PAGE_SIZE as u32;
                (first..=last).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Whether `key`'s value is answered from its key page alone.
    pub fn inline(&self, key: &[u8]) -> bool {
        self.needed(key).is_empty()
    }

    /// Bytes of the table's group region with keys of `prefix`.
    pub fn region_bytes(&self, prefix: &str) -> u64 {
        self.groups_of(prefix)
            .iter()
            .map(|&o| self.geo.len[o as usize] * PS)
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Reads

/// The reads in `log` of the table `file`.
pub fn table_reads(log: &LogFs, file: &str) -> Vec<Read> {
    log.take().into_iter().filter(|r| r.file == file).collect()
}

/// Whether a read covers logical page `page`.
pub fn covers(r: &Read, page: u32) -> bool {
    let at = u64::from(page) * PS;
    r.offset <= at && at < r.offset + r.len
}

/// `get(key)` checked against the model; the reads it made.
pub fn get_logged(db: &Db, log: &LogFs, s: &Store, key: &[u8], ctx: &str) -> Vec<Read> {
    log.take();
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
    table_reads(log, &s.file)
}

// ---------------------------------------------------------------------------
// The cache's invariants

/// The charge and capacity invariants of the `cache_*` tests: the charge
/// is at most `capacity`, and it is exactly the resident pages' charge.
pub fn assert_charge(db: &Db, capacity: u64, ctx: &str) {
    let usage = db.cache_usage();
    let entries = db.cache_entries();
    assert!(
        usage <= capacity,
        "{ctx}: the cache holds {usage} B, past its capacity {capacity} B"
    );
    assert_eq!(
        usage,
        entries * PAGE_COST,
        "{ctx}: the charge ({usage} B) is not the {entries} resident pages times {PAGE_COST} B"
    );
}

/// Pages of `PAGE_COST` a cache of `capacity` bytes holds at most.
pub fn capacity_pages(capacity: u64) -> u64 {
    capacity / PAGE_COST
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

// ---------------------------------------------------------------------------
// Key pages against a stream of run pages (acceptance 5)

/// The share workload's store: regions
///
/// - `k`: `k_keys` keys of [`quarter_runs`] (groups with runs, three
///   pages each; their inline keys read the key page alone);
/// - `d`: `d_keys` keys of 100 B (groups with no run: the `Data` class of
///   design 04 §2.3);
/// - `t`: `t_keys` keys of 1,500 B (a long run per group; reading every
///   key of the region reads every run page once, a stream of run pages
///   that are each needed by a `get`).
pub fn share_store(ctx: &str, k_keys: usize, d_keys: usize, t_keys: usize) -> Store {
    Store::build(
        ctx,
        &[
            Region::new("d", d_keys, all_inline),
            Region::new("k", k_keys, quarter_runs),
            Region::new("t", t_keys, all_run),
        ],
    )
}

/// One inline key of each group of `groups`, at most `max`: a key whose
/// `get` reads its key page and nothing else.
pub fn inline_key_per_group(s: &Store, groups: &[u32], max: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for &o in groups {
        if out.len() == max {
            break;
        }
        if let Some(k) = s
            .keys_of(o)
            .into_iter()
            .find(|k| s.model.contains_key(k) && s.inline(k))
        {
            out.push(k);
        }
    }
    out
}

/// What [`key_pages_against_a_run_stream`] measured.
#[derive(Debug, Clone, Copy)]
pub struct StreamResult {
    /// The key pages loaded first.
    pub loaded: u64,
    /// Of those, the ones still resident after the stream (a `get` of
    /// their key read nothing).
    pub kept: u64,
    /// Run pages the stream read (each a miss, then inserted).
    pub stream_pages: u64,
    /// Key pages of the stream's own groups.
    pub stream_key_pages: u64,
    /// Pages the cache holds at most.
    pub capacity_pages: u64,
}

/// Acceptance 5's workload on `db` (a fresh reopen of `s`):
///
/// 1. `get` each of `keys` twice (each reads its key page alone: inline
///    values), so their key pages are resident and referenced; all of them
///    must then be hits (else the set did not fit: a test bug);
/// 2. `get` every key of the `t` region in order: each needs one or two
///    run pages, and every run page of the region is read once (a stream
///    of run pages, admitted as a `get` needs them), plus the region's
///    key pages;
/// 3. `get` each of `keys` again and count those that read nothing: the
///    key pages kept.
///
/// The charge invariants are checked after each phase.
pub fn key_pages_against_a_run_stream(
    db: &Db,
    log: &LogFs,
    s: &Store,
    keys: &[Vec<u8>],
    capacity: u64,
    ctx: &str,
) -> StreamResult {
    for _ in 0..2 {
        for k in keys {
            get_logged(db, log, s, k, ctx);
        }
    }
    let mut resident = 0u64;
    for k in keys {
        if get_logged(db, log, s, k, ctx).is_empty() {
            resident += 1;
        }
    }
    assert_eq!(
        resident,
        keys.len() as u64,
        "{ctx}: test bug: only {resident} of {} key pages stayed resident before the stream",
        keys.len()
    );
    assert_charge(db, capacity, &format!("{ctx}: after loading the key pages"));

    let t_groups = s.groups_of("t");
    for &o in &t_groups {
        for k in s.keys_of(o) {
            get_logged(db, log, s, &k, ctx);
        }
    }
    let stream_pages = t_groups.iter().map(|&o| s.run_pages(o)).sum();
    assert_charge(db, capacity, &format!("{ctx}: after the stream"));

    let mut kept = 0u64;
    for k in keys {
        if get_logged(db, log, s, k, ctx).is_empty() {
            kept += 1;
        }
    }
    assert_charge(db, capacity, &format!("{ctx}: after the probe"));
    StreamResult {
        loaded: keys.len() as u64,
        kept,
        stream_pages,
        stream_key_pages: t_groups.len() as u64,
        capacity_pages: capacity_pages(capacity),
    }
}
