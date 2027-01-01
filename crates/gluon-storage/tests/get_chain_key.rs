//! The block cache holds the blocks of every table apart, and a cache hit makes no read
//! of a file, by `Db::get`, `Db::get_at`, `Db::multi_get` and `Db::scan`.
//!
//! - **Two tables never collide.** Six L0 tables hold the same keys with
//!   values of the same length, so their blocks sit at the same offsets;
//!   snapshots between the flushes make one key's read visit every table.
//!   Every read is checked against the model, from a cold and then a warm
//!   cache, in L0 and again after compaction to L1.
//!
//! Seeds: `GLUON_GET_CHAIN_KEY_SEEDS` (default 2); `GLUON_GET_CHAIN_KEY_SEED`
//! replays one.

mod get_chain_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use get_chain_util::{CountFs, seeds, tables};
use gluon_storage::cache::BlockCache;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

const DIR: &str = "/db";

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

// ---------------------------------------------------------------------------
// Db

fn db_opts(cache: u64) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 64 << 20;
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

/// `Db::get`, `Db::get_at` and `Db::multi_get` hits over L0 and L1 make no
/// `Fs` read.
#[test]
fn db_hits_read_no_file() {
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
            assert_eq!(db.get(&key(i)).unwrap(), Some(want(i)), "{level}: get {i}");
            assert_eq!(
                db.get_at(&snap, &key(i)).unwrap(),
                Some(format!("old{i}").into_bytes()),
                "{level}: get_at {i}"
            );
        }
        let ks: Vec<Vec<u8>> = (0..N).step_by(11).map(key).collect();
        let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
        let got = db.multi_get(&refs).unwrap();
        for (j, g) in got.iter().enumerate() {
            let i = j as u32 * 11;
            assert_eq!(
                g.as_deref(),
                Some(want(i).as_slice()),
                "{level}: multi_get {i}"
            );
        }
        assert_eq!(cfs.ctl.reads(), reads, "{level}: hits made Fs reads");

        if level == "L0" {
            db.compact().unwrap();
            assert!(db.shape().tables[0] == 0, "premise: L0 compacted");
        }
    }
    drop(snap);
}

/// Scans over cached blocks make no `Fs` read.
#[test]
fn scan_hits_read_no_file() {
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
        let got = db.scan(&key(start), None, 60).unwrap();
        let want: Vec<(Vec<u8>, Vec<u8>)> = (start..(start + 60).min(N))
            .map(|i| (key(i), format!("val{i}").into_bytes()))
            .collect();
        assert!(got == want, "scan from {start}");
    }
    assert_eq!(
        cfs.ctl.reads(),
        reads,
        "scans over cached blocks made Fs reads"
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
        // The tables hold entries of the same sizes in the same order, so equal
        // file lengths mean the same layout, and several 4 KiB pages mean
        // several cache keys per table.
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
