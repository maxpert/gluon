//! Slice 024, acceptance 2: the block cache is keyed by `(table number,
//! block index)`, the index taken from the fence position, so a cache hit
//! reads no block handle from the table's index; the handle is read only on
//! a miss (requirement 1).
//!
//! - **No handle read on a hit.** `testing::debug_handle_reads` is a
//!   debug-only thread-local count of data-block handle reads, the pattern
//!   of `fence::debug_search_count`. A hit through `Table::get`, `Db::get`,
//!   `Db::get_at` and `Db::multi_get` moves it by 0; a miss moves it. In
//!   release builds it is `None` and these tests check only results and
//!   `Fs` reads.
//! - **Scans** over cached blocks are checked separately
//!   ([`scan_hits_read_no_handle`]): the spec's "a hit makes no read of the
//!   index's handle arrays" is read as covering every cache probe, the
//!   iterator's included (see the red-commit report).
//! - **Two tables never collide.** Six L0 tables hold the same keys with
//!   values of the same length, so their blocks sit at the same indices
//!   and offsets; snapshots between the flushes make one key's read visit
//!   every table. Every read is checked against the model, from a cold and
//!   then a warm cache, in L0 and again after compaction to L1.
//! - **A block index past the end** is an error, never a panic, through
//!   `testing::block_payload_len`, the block lookup path by index.
//!
//! Seeds: `GLUON_GET_CHAIN_KEY_SEEDS` (default 2); `GLUON_GET_CHAIN_KEY_SEED`
//! replays one.

mod get_chain_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use get_chain_util::{CountFs, blocks, delta, fence_searches, handle_reads, seeds, tables};
use gluon_storage::cache::BlockCache;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, key_hash};
use gluon_storage::testing::{
    self, Table, TableBuilder, TableOptions, block_payload_len, open_with_cache, table_path,
};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

const DIR: &str = "/db";

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

/// A table at `db/{number}` of `n` keys, each with `versions` versions
/// (seqs `i * 8 + 1 ..= i * 8 + versions`, newest first), small blocks.
fn build_table(fs: &Arc<dyn Fs>, number: u64, n: u32, versions: u64) -> std::path::PathBuf {
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = table_path(Path::new("db"), number);
    let o = TableOptions {
        block_bytes: 256,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(fs, &path, number, o).unwrap();
    for i in 0..n {
        for s in (1..=versions).rev() {
            let seq = u64::from(i) * 8 + s;
            let v = format!("v{i}:{seq}");
            b.add(&key(i), seq, Kind::Value, v.as_bytes()).unwrap();
        }
    }
    b.finish().unwrap();
    path
}

/// `Table::get` of each block's last internal key: the first get misses
/// (and reads a handle), the second hits (and reads none). Also at older
/// snapshots, whose versions may lie in other blocks.
#[test]
fn table_get_hit_reads_no_handle() {
    let sim: Arc<dyn Fs> = Arc::new(SimFs::new());
    let cfs = CountFs::new(sim);
    let fs = cfs.arc();
    let path = build_table(&fs, 7, 300, 3);
    let t = open_with_cache(&fs, &path, 7, 8 << 20).unwrap();
    let n = t.block_count();
    assert!(n > 20, "premise: {n} blocks");

    for i in 0..n {
        let (k, s) = t.index_entry(i).map(|(k, s)| (k.to_vec(), s)).unwrap();
        let ctx = format!("block {i}, key {:?} at {s}", String::from_utf8_lossy(&k));
        let reads = cfs.ctl.reads();
        let (miss, h) = delta(handle_reads, || t.get(&k, s).unwrap());
        assert!(miss.is_some(), "{ctx}: the block's last key");
        assert_eq!(
            cfs.ctl.reads() - reads,
            1,
            "{ctx}: premise: the first get misses"
        );
        if let Some(h) = h {
            assert!(
                h >= 1,
                "{ctx}: a miss must read the block's handle; counted {h}"
            );
        }

        let reads = cfs.ctl.reads();
        let ((hit, h), f) = delta(fence_searches, || {
            delta(handle_reads, || t.get(&k, s).unwrap())
        });
        assert_eq!(hit, miss, "{ctx}: hit and miss agree");
        assert_eq!(
            cfs.ctl.reads(),
            reads,
            "{ctx}: premise: the second get hits"
        );
        if let Some(f) = f {
            assert_eq!(f, 1, "{ctx}: the hit still searches the fence once");
        }
        assert_eq!(
            h,
            cfg!(debug_assertions).then_some(0),
            "{ctx}: a hit read a handle"
        );
    }

    // Every key at every snapshot, now that every block is cached.
    let reads = cfs.ctl.reads();
    for i in 0..300u32 {
        for snap in [
            MAX_SEQ,
            u64::from(i) * 8 + 2,
            u64::from(i) * 8 + 1,
            u64::from(i) * 8,
        ] {
            let (got, h) = delta(handle_reads, || t.get(&key(i), snap).unwrap());
            let want = (1..=3u64)
                .rev()
                .map(|s| u64::from(i) * 8 + s)
                .find(|&seq| seq <= snap)
                .map(|seq| (seq, Kind::Value, format!("v{i}:{seq}").into_bytes()));
            assert_eq!(got, want, "key {i} at {snap}");
            assert_eq!(
                h,
                cfg!(debug_assertions).then_some(0),
                "key {i} at {snap}: a hit read a handle"
            );
        }
        // An absent key whose filter probe passes reaches a cached block.
        for j in 0..4 {
            let k = format!("key{i:06}m{j}").into_bytes();
            if !t.may_contain(key_hash(&k)) {
                continue;
            }
            let (got, h) = delta(handle_reads, || t.get(&k, MAX_SEQ).unwrap());
            assert_eq!(got, None, "absent key {k:?}");
            assert_eq!(
                h,
                cfg!(debug_assertions).then_some(0),
                "absent key {k:?} in a cached block: a hit read a handle"
            );
        }
    }
    assert_eq!(cfs.ctl.reads(), reads, "every block is cached: no reads");
}

// ---------------------------------------------------------------------------
// Db

fn db_opts(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.block_bytes = 512;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o.background = Background::Inline;
        o
    }
}

fn put_all(db: &Db, keys: impl Iterator<Item = u32>, val: impl Fn(u32) -> Vec<u8>) {
    let mut b = WriteBatch::new();
    for i in keys {
        b.put(&key(i), &val(i));
        if b.len() >= 256 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
}

/// `Db::get`, `Db::get_at` and `Db::multi_get` hits over L0 and L1 read no
/// handle and make no `Fs` read.
#[test]
fn db_hits_read_no_handle() {
    const N: u32 = 1200;
    let cfs = CountFs::new(Arc::new(SimFs::new()));
    let db = Db::open(cfs.arc(), Path::new(DIR), db_opts(8 << 20)).unwrap();
    put_all(&db, 0..N, |i| format!("old{i}").into_bytes());
    db.flush().unwrap();
    let snap = db.snapshot();
    put_all(&db, (0..N).filter(|i| i % 3 == 0), |i| {
        format!("new{i}").into_bytes()
    });
    db.flush().unwrap();
    let want = |i: u32| {
        if i.is_multiple_of(3) {
            format!("new{i}")
        } else {
            format!("old{i}")
        }
        .into_bytes()
    };

    for level in ["L0", "L1"] {
        // Warm: every block of every table, at both reads.
        for i in 0..N {
            assert_eq!(
                db.get(&key(i)).unwrap(),
                Some(want(i)),
                "{level}: warm get {i}"
            );
            assert_eq!(
                db.get_at(&snap, &key(i)).unwrap(),
                Some(format!("old{i}").into_bytes()),
                "{level}: warm get_at {i}"
            );
        }
        let reads = cfs.ctl.reads();
        for i in (0..N).step_by(7) {
            let (got, h) = delta(handle_reads, || db.get(&key(i)).unwrap());
            assert_eq!(got, Some(want(i)), "{level}: get {i}");
            assert_eq!(
                h,
                cfg!(debug_assertions).then_some(0),
                "{level}: Db::get hit of key {i} read a handle"
            );
            let (got, h) = delta(handle_reads, || db.get_at(&snap, &key(i)).unwrap());
            assert_eq!(
                got,
                Some(format!("old{i}").into_bytes()),
                "{level}: get_at {i}"
            );
            assert_eq!(
                h,
                cfg!(debug_assertions).then_some(0),
                "{level}: Db::get_at hit of key {i} read a handle"
            );
        }
        let ks: Vec<Vec<u8>> = (0..N).step_by(11).map(key).collect();
        let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
        let (got, h) = delta(handle_reads, || db.multi_get(&refs).unwrap());
        for (j, g) in got.iter().enumerate() {
            let i = j as u32 * 11;
            assert_eq!(
                g.as_deref(),
                Some(want(i).as_slice()),
                "{level}: multi_get {i}"
            );
        }
        assert_eq!(
            h,
            cfg!(debug_assertions).then_some(0),
            "{level}: Db::multi_get hits read handles"
        );
        assert_eq!(cfs.ctl.reads(), reads, "{level}: hits made Fs reads");

        if level == "L0" {
            db.compact().unwrap();
            assert!(db.shape().tables[0] == 0, "premise: L0 compacted");
        }
    }
    drop(snap);
}

/// Scans and table iterators over cached blocks read no handle: the
/// iterator probes the cache by block index as a point read does. (A
/// reading of the spec; see the module notes.)
#[test]
fn scan_hits_read_no_handle() {
    const N: u32 = 1500;
    let cfs = CountFs::new(Arc::new(SimFs::new()));
    let db = Db::open(cfs.arc(), Path::new(DIR), db_opts(8 << 20)).unwrap();
    put_all(&db, 0..N, |i| format!("val{i}").into_bytes());
    db.flush().unwrap();
    db.compact().unwrap();
    // Warm: a full scan fills every block.
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), N as usize);

    let reads = cfs.ctl.reads();
    for start in (0..N).step_by(97) {
        let (got, h) = delta(handle_reads, || db.scan(&key(start), None, 60).unwrap());
        let want: Vec<(Vec<u8>, Vec<u8>)> = (start..(start + 60).min(N))
            .map(|i| (key(i), format!("val{i}").into_bytes()))
            .collect();
        assert!(got == want, "scan from {start}");
        assert_eq!(
            h,
            cfg!(debug_assertions).then_some(0),
            "a scan from key {start} over cached blocks read a handle"
        );
    }
    assert_eq!(
        cfs.ctl.reads(),
        reads,
        "scans over cached blocks made Fs reads"
    );

    // A table iterator over a table with its own cache.
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let path = build_table(&fs, 9, 400, 2);
    let t = open_with_cache(&fs, &path, 9, 8 << 20).unwrap();
    let mut it = t.iter();
    let mut count = 0;
    while it.next().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 800, "premise: full iteration");
    let (got, h) = delta(handle_reads, || {
        let mut it = t.iter();
        it.seek(&key(123)).unwrap();
        let mut keys = Vec::new();
        for _ in 0..200 {
            keys.push(it.next().unwrap().unwrap().key);
        }
        keys
    });
    assert_eq!(got[0], key(123));
    assert_eq!(got[199], key(222));
    assert_eq!(
        h,
        cfg!(debug_assertions).then_some(0),
        "TableIter::seek and next over cached blocks read a handle"
    );
}

// ---------------------------------------------------------------------------
// Collisions

/// A fixed-length value naming the round and the key.
fn round_value(round: u32, i: u32) -> Vec<u8> {
    format!("r{round:02}k{i:06}______").into_bytes()
}

/// Six tables at the same block indices and offsets in one cache: every
/// read at every snapshot returns its own table's value.
#[test]
fn tables_never_collide_in_the_shared_cache() {
    const N: u32 = 400;
    const ROUNDS: u32 = 6;
    for seed in seeds("GET_CHAIN_KEY", 2) {
        let ctx0 = format!("seed {seed}");
        let mut rng = SimRng::new(seed ^ 0x0024_C011);
        let cfs = CountFs::new(Arc::new(SimFs::new()));
        let db = Db::open(cfs.arc(), Path::new(DIR), db_opts(8 << 20)).unwrap();
        let mut snaps: Vec<(Snapshot, u32)> = Vec::new();
        for round in 0..ROUNDS {
            put_all(&db, 0..N, |i| round_value(round, i));
            db.flush().unwrap();
            snaps.push((db.snapshot(), round));
        }
        // Premise: every table has the same blocks at the same offsets, so
        // a key without the table number would collide.
        let paths = tables(&*cfs.inner, Path::new(DIR));
        assert_eq!(
            paths.len(),
            ROUNDS as usize,
            "{ctx0}: premise: one table per round"
        );
        // Slice 040 re-baseline (format-neutral): the tables hold entries
        // of the same sizes in the same order, so equal file lengths mean
        // the same layout (v1 blocks or v2 pages), and several 4 KiB pages
        // mean several cache keys per table.
        let layout: Vec<u64> = paths
            .iter()
            .map(|p| cfs.inner.open(p).unwrap().len())
            .collect();
        assert!(
            layout[0] >= 4 * 4096,
            "{ctx0}: premise: a table of {} bytes",
            layout[0]
        );
        assert!(
            layout.iter().all(|l| l == &layout[0]),
            "{ctx0}: premise: tables differ in length: {layout:?}"
        );

        for level in ["L0", "L1"] {
            for pass in ["cold", "warm"] {
                let ctx = format!("{ctx0}, {level}, {pass}");
                let reads = cfs.ctl.reads();
                // Every (key, snapshot) pair, in a seeded order.
                let mut probes: Vec<(u32, usize)> = (0..N)
                    .flat_map(|i| (0..snaps.len()).map(move |s| (i, s)))
                    .collect();
                for j in (1..probes.len()).rev() {
                    let r = rng.below(j as u64 + 1) as usize;
                    probes.swap(j, r);
                }
                for (i, s) in probes {
                    let (snap, round) = &snaps[s];
                    assert_eq!(
                        db.get_at(snap, &key(i)).unwrap(),
                        Some(round_value(*round, i)),
                        "{ctx}: key {i} at the snapshot of round {round}"
                    );
                }
                for i in (0..N).step_by(13) {
                    assert_eq!(
                        db.get(&key(i)).unwrap(),
                        Some(round_value(ROUNDS - 1, i)),
                        "{ctx}: latest key {i}"
                    );
                }
                let ks: Vec<Vec<u8>> = (0..N).step_by(5).map(key).collect();
                let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
                for (snap, round) in &snaps {
                    let got: Vec<Option<Vec<u8>>> =
                        refs.iter().map(|k| db.get_at(snap, k).unwrap()).collect();
                    for (j, g) in got.iter().enumerate() {
                        let i = j as u32 * 5;
                        assert_eq!(
                            g.as_deref(),
                            Some(round_value(*round, i).as_slice()),
                            "{ctx}: key {i} at round {round}"
                        );
                    }
                }
                let got = db.multi_get(&refs).unwrap();
                for (j, g) in got.iter().enumerate() {
                    let i = j as u32 * 5;
                    assert_eq!(
                        g.as_deref(),
                        Some(round_value(ROUNDS - 1, i).as_slice()),
                        "{ctx}: multi_get key {i}"
                    );
                }
                if pass == "warm" {
                    assert_eq!(
                        cfs.ctl.reads(),
                        reads,
                        "{ctx}: every block is cached, yet reads were made"
                    );
                }
            }
            if level == "L0" {
                db.compact().unwrap();
                let shape = db.shape();
                assert_eq!(shape.tables[0], 0, "{ctx0}: premise: L0 compacted");
            }
        }
    }
}

/// The cache itself keeps `(table, index)` pairs apart, including pairs a
/// lossy key (a sum, an xor, a shift) would merge.
#[test]
fn cache_keys_by_table_and_index_are_distinct() {
    let c: BlockCache<u64> = BlockCache::with_shards(64 << 20, 4);
    let mut want = BTreeMap::new();
    for t in 0..48u64 {
        for i in 0..48u64 {
            let v = t * 1000 + i;
            c.insert(t, i, Arc::new(v), 64);
            want.insert((t, i), v);
        }
    }
    for t in [1u64 << 32, (1 << 32) + 1, u64::MAX, u64::MAX - 1] {
        for i in [0u64, 1, 1 << 32, u64::MAX] {
            let v = t.wrapping_mul(31) ^ i;
            c.insert(t, i, Arc::new(v), 64);
            want.insert((t, i), v);
        }
    }
    for (&(t, i), &v) in &want {
        assert_eq!(c.get(t, i).as_deref(), Some(&v), "table {t}, index {i}");
    }
    assert_eq!(c.entries(), want.len() as u64);
}

// ---------------------------------------------------------------------------
// Index past the end

/// Runs `f`, turning a panic into a failure that names `what`.
fn no_panic<T>(what: &str, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(e) => {
            let msg = e
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| e.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            panic!("{what}: panicked instead of returning an error: {msg}")
        }
    }
}

/// Every valid index gives its block's payload length (from the index,
/// parsed independently), a hit reads no handle, and every index at or past
/// the end is an error that reads and caches nothing.
#[test]
fn block_index_past_the_end_is_an_error() {
    let sim: Arc<dyn Fs> = Arc::new(SimFs::new());
    let cfs = CountFs::new(Arc::clone(&sim));
    let fs = cfs.arc();
    let path = build_table(&fs, 11, 200, 2);
    let want = blocks(&*sim, &path);
    for cached in [true, false] {
        let t: Arc<Table> = if cached {
            open_with_cache(&fs, &path, 11, 8 << 20).unwrap()
        } else {
            Table::open(&fs, &path, 11).unwrap()
        };
        let n = t.block_count();
        assert_eq!(n, want.len(), "premise");
        for (i, b) in want.iter().enumerate() {
            let ctx = format!("cached {cached}, block {i}");
            let got = no_panic(&ctx, || block_payload_len(&t, i)).unwrap();
            assert_eq!(got, b.len, "{ctx}: payload length");
            if cached {
                let reads = cfs.ctl.reads();
                let (got, h) = delta(handle_reads, || block_payload_len(&t, i).unwrap());
                assert_eq!(got, b.len, "{ctx}: payload length on a hit");
                assert_eq!(cfs.ctl.reads(), reads, "{ctx}: the second lookup must hit");
                assert_eq!(
                    h,
                    cfg!(debug_assertions).then_some(0),
                    "{ctx}: a hit by index read a handle"
                );
            }
        }
        let usage = testing::cache_usage(&t);
        let reads = cfs.ctl.reads();
        for bad in [
            n,
            n + 1,
            n + 1000,
            u32::MAX as usize,
            u32::MAX as usize + 1,
            usize::MAX / 2,
            usize::MAX - 1,
            usize::MAX,
        ] {
            let ctx = format!("cached {cached}, index {bad} of {n} blocks");
            let r = no_panic(&ctx, || block_payload_len(&t, bad));
            assert!(r.is_err(), "{ctx}: expected an error, got {r:?}");
        }
        assert_eq!(
            cfs.ctl.reads(),
            reads,
            "cached {cached}: a bad index read the file"
        );
        assert_eq!(
            testing::cache_usage(&t),
            usage,
            "cached {cached}: a bad index changed the cache"
        );
        // The table still reads after the errors.
        let (k, s) = t.index_entry(n - 1).map(|(k, s)| (k.to_vec(), s)).unwrap();
        assert!(
            t.get(&k, s).unwrap().is_some(),
            "cached {cached}: last block"
        );
    }
}
