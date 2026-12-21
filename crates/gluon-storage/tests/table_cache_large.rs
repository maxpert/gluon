//! Slice 029, acceptance 5: old limits now work.
//!
//! A store of 600 or more tables is built on a `SimFs` with no cap, then
//! reopened under a [`CapFs`] that refuses any handle past 64, as a
//! process at a low `RLIMIT_NOFILE` would. It must open, read correctly
//! (every key by `get`, `multi_get` batches, a full scan and range scans),
//! take writes, flushes and compactions, close, and reopen, with nothing
//! refused and the handle peaks within `max_open_files + FIXED_HANDLES`.
//!
//! On the parent commit the reopen fails: every table is opened at open
//! and kept open, so the 62nd table open past the WAL, manifest and lock is
//! refused.
//!
//! `max_open_files` is set explicitly, to 48: the derived default is at
//! least 64, which with the fixed handles would not fit a 64-handle cap
//! (see the report's ambiguity note).
//!
//! Seeds: `GLUON_TC_SEEDS` (default 1), `GLUON_TC_SEED=n` replays one.

mod table_cache_util;

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const CAP: u64 = 64;
const MAX_OPEN: usize = 48;
const KEYS: u64 = 12_000;

fn options(max_open: Option<usize>) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 10;
    o.wal_segment_bytes = 64 << 10;
    o.block_bytes = 256;
    o.table_bytes = 2 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 1;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 64 << 10;
    o.background = Background::Inline;
    o.max_open_files = max_open;
    o
}

fn key(i: u64) -> Vec<u8> {
    format!("t{i:07}").into_bytes()
}

fn value(i: u64, v: u64) -> Vec<u8> {
    let mut out = format!("{i}:{v}:").into_bytes();
    out.resize(60 + (i % 80) as usize, b'a' + (v % 26) as u8);
    out
}

fn write_all(db: &Db, model: &mut Model, ids: &[u64], v: u64, ctx: &str) {
    for chunk in ids.chunks(16) {
        let mut b = WriteBatch::new();
        for &i in chunk {
            let val = value(i, v);
            b.put(&key(i), &val);
            model.insert(key(i), val);
        }
        db.write(&b, false)
            .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
    }
}

/// Reads every key, in `multi_get` batches and by `get`, a full scan, and
/// random range scans.
fn read_all(db: &Db, model: &Model, rng: &mut SimRng, ctx: &str) {
    let extra: Vec<Vec<u8>> = (KEYS..KEYS + 10).map(key).collect();
    assert_db_eq(db, model, &extra, ctx);
    let keys: Vec<Vec<u8>> = (0..KEYS + 10).map(key).collect();
    for chunk in keys.chunks(97) {
        let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
        let got = db
            .multi_get(&refs)
            .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
        for (k, g) in chunk.iter().zip(&got) {
            assert_eq!(g.as_ref(), model.get(k), "{ctx}: multi_get {}", show(k));
        }
    }
    for _ in 0..200 {
        let start = key(rng.below(KEYS));
        let end = key(rng.below(KEYS));
        let limit = 1 + rng.below(2000) as usize;
        let got = db
            .scan(&start, Some(&end), limit)
            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let want = model_scan(model, &start, Some(&end), limit);
        if got != want {
            panic!("{ctx}: scan: {}", diff(&got, &want));
        }
    }
}

fn large_store(seed: u64) {
    let ctx = format!("seed {seed}");
    let mut rng = SimRng::new(seed ^ 0x600);
    let sim = SimFs::new();
    let mut model = Model::new();

    // Build: every key in random order, then a second version of a third
    // of them, on an uncapped file system.
    {
        let fs = CapFs::new(Arc::new(sim.clone()), u64::MAX);
        let db = open(fs.arc(), options(None)).unwrap_or_else(|e| panic!("{ctx}: build open: {e}"));
        let mut ids: Vec<u64> = (0..KEYS).collect();
        for i in (1..ids.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            ids.swap(i, j);
        }
        write_all(&db, &mut model, &ids, 1, &ctx);
        let third: Vec<u64> = ids.iter().copied().filter(|i| i % 3 == 0).collect();
        write_all(&db, &mut model, &third, 2, &ctx);
        db.flush().unwrap();
        db.compact().unwrap();
        let tables = table_count(&db);
        assert!(
            tables >= 600 && nonempty_levels(&db) >= 3,
            "{ctx}: fixture: {tables} tables, want 600+ over 3+ levels; {:?}",
            db.shape()
        );
        db.close().unwrap();
    }

    // Reopen under a 64-handle cap.
    let fs = CapFs::new(Arc::new(sim), CAP);
    let ctx = format!("{ctx}, under a {CAP}-handle cap");
    let db = open(fs.arc(), options(Some(MAX_OPEN))).unwrap_or_else(|e| {
        panic!(
            "{ctx}: open of a store of 600+ tables: {e}; {:?}",
            fs.snap()
        )
    });
    let tables = table_count(&db) as u64;
    assert!(tables >= 600, "{ctx}: {tables} tables after reopen");
    read_all(&db, &model, &mut rng, &ctx);
    assert_eq!(
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{ctx}: check_table_cache: {e}")),
        tables,
        "{ctx}: check_table_cache visits every table"
    );
    assert_handles_bounded(&fs.snap(), MAX_OPEN as u64, &ctx);

    // Writes, flushes and compactions under the cap.
    let some: Vec<u64> = (0..KEYS).filter(|i| i % 5 == 1).collect();
    write_all(&db, &mut model, &some, 3, &ctx);
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    db.compact()
        .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
    read_all(&db, &model, &mut rng, &format!("{ctx}, after writes"));
    let st = db.table_cache_stats();
    assert!(
        st.open <= MAX_OPEN as u64 && st.evicted > 0,
        "{ctx}: the cache must stay within {MAX_OPEN} tables and evict; {st:?}"
    );
    assert_handles_bounded(&fs.snap(), MAX_OPEN as u64, &format!("{ctx}, after writes"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    assert_eq!(fs.snap().total(), 0, "{ctx}: handles left after close");

    // And once more, from a cold open.
    fs.reset_peaks();
    let db = open(fs.arc(), options(Some(MAX_OPEN)))
        .unwrap_or_else(|e| panic!("{ctx}: second reopen: {e}"));
    read_all(&db, &model, &mut rng, &format!("{ctx}, second reopen"));
    assert_handles_bounded(
        &fs.snap(),
        MAX_OPEN as u64,
        &format!("{ctx}, second reopen"),
    );
    db.close().unwrap();
}

#[test]
fn six_hundred_tables_under_a_64_handle_cap() {
    for_each_seed(
        "six_hundred_tables_under_a_64_handle_cap",
        "GLUON_TC_SEEDS",
        "GLUON_TC_SEED",
        1,
        large_store,
    );
}
