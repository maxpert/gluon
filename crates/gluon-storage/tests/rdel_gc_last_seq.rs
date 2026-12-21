//! Slice 049e, red-test answer 9 (`the design notes`
//! §12): the recovered last sequence is at least every acknowledged
//! sequence, even after GC dropped every table that held the newest one.
//!
//! Each seed writes synced puts, then synced range deletes over every key
//! (so the newest acknowledged sequence is a range delete's), flushes and
//! runs `compact_all` with no snapshot: GC drops every version and every
//! fragment, and the store holds no table. It may then write and GC one
//! more round. The store then dies (a clean drop, a process crash or a
//! power loss, by seed), reopens, and its next write must take a sequence
//! above every acknowledged one; every key reads absent.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20), `GLUON_CRASH_SEED=n` replays
//! one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_last_seq`.

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CRASH_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    (0..n).collect()
}

fn open(fs: &SimFs, o: &Options, ctx: &str) -> Db {
    let dynfs: Arc<dyn Fs> = Arc::new(fs.clone());
    Db::open(dynfs, Path::new(DIR), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

fn key(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// Synced puts of `keys` keys, then synced range deletes over all of
/// them (the last one unbounded), flush and `compact_all`. Returns the
/// newest acknowledged sequence.
fn round(db: &Db, rng: &mut SimRng, keys: u64, ctx: &str) -> Seq {
    let mut prev = 0;
    for i in 0..keys {
        let mut b = WriteBatch::new();
        b.put(&key(i), format!("v{i}").as_bytes());
        prev = db
            .write(&b, true)
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
    }
    // Disjoint deletes over [k0000, k{keys}), in random-sized runs, then
    // one unbounded delete from the first key, the newest write.
    let mut lo = 0;
    while lo < keys {
        let hi = (lo + 1 + rng.below(8)).min(keys);
        let mut b = WriteBatch::new();
        b.delete_range(&key(lo), Some(&key(hi)));
        prev = db
            .write(&b, true)
            .unwrap_or_else(|e| panic!("{ctx}: delete_range: {e}"));
        lo = hi;
    }
    let mut b = WriteBatch::new();
    b.delete_range(&key(0), None);
    let last = db
        .write(&b, true)
        .unwrap_or_else(|e| panic!("{ctx}: delete_range: {e}"));
    assert!(last > prev, "{ctx}: sequences grow");
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    last
}

fn run_seed(seed: u64) {
    let ctx = format!("rdel_gc_last_seq seed {seed} (replay: GLUON_CRASH_SEED={seed})");
    let mut rng = SimRng::new(seed ^ 0x049e_1a57);
    let mut o = Options::legacy_runs();
    o.background = Background::Inline;
    o.memtable_bytes = 64 << 10;
    o.wal_segment_bytes = 32 << 10;
    o.reserve_bytes = Some(0);
    // The smallest manifest on some seeds, so that rolls (whose snapshot
    // record carries the last sequence) come sooner.
    if rng.chance(1, 2) {
        o.max_manifest_bytes = 64 << 10;
    }
    let fs = SimFs::new();
    let db = open(&fs, &o, &ctx);
    let keys = 20 + rng.below(200);
    let mut last = round(&db, &mut rng, keys, &ctx);
    if rng.chance(1, 2) {
        last = round(&db, &mut rng, keys, &format!("{ctx}: second round"));
    }
    let s = db.range_del_stats();
    assert!(
        s.gc_versions_dropped > 0 && s.gc_floors_dropped > 0,
        "{ctx}: fixture: GC dropped versions and floors: {s:?}"
    );
    let tables: usize = db.shape().tables.iter().sum();
    assert_eq!(
        tables, 0,
        "{ctx}: fixture: GC dropped every table, the newest sequence's included"
    );
    let how = rng.below(3);
    let boot = match how {
        0 => {
            drop(db);
            fs
        }
        1 => {
            let img = fs.crash(CrashKind::Process, &mut rng);
            drop(db);
            img
        }
        _ => {
            let img = fs.crash(CrashKind::PowerLoss, &mut rng);
            drop(db);
            img
        }
    };
    let ctx = format!(
        "{ctx}: after {} (newest acknowledged sequence {last})",
        ["a clean drop", "a process crash", "a power loss"][how as usize]
    );
    let db = open(&boot, &o, &ctx);
    for i in 0..keys {
        assert_eq!(
            db.get(&key(i))
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}")),
            None,
            "{ctx}: k{i:04} is under an acknowledged range delete"
        );
    }
    let mut b = WriteBatch::new();
    b.put(b"next", b"v");
    let next = db
        .write(&b, true)
        .unwrap_or_else(|e| panic!("{ctx}: the next write: {e}"));
    assert!(
        next > last,
        "{ctx}: the next write took sequence {next}, not above the acknowledged {last}"
    );
    assert_eq!(
        db.get(b"next")
            .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
            .as_deref(),
        Some(&b"v"[..]),
        "{ctx}: the next write reads back"
    );
}

#[test]
fn last_seq_survives_gc_of_every_table() {
    for seed in seeds() {
        run_seed(seed);
    }
}
