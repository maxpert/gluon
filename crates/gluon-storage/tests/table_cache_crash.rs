//! Slice 029, acceptance 3 ("crash suites stay green"), with the table
//! cache under pressure: crash and recover cycles over `SimFs` with
//! `max_open_files = 4`, so flushes, compactions and reads evict and
//! reopen tables all the time, and a crash can land between a compaction's
//! manifest edit and the deletion of inputs a cached or evicted table
//! still names.
//!
//! Each seed runs several cycles in `Inline` or `Manual` mode (by seed).
//! A cycle opens the store, checks it against the model (every key, a full
//! scan, and every table of the version through
//! `Db::check_table_cache`), then runs random synced writes, reads, scans,
//! background steps, flushes and compactions, with a power cut planned
//! after a random number of mutating operations (or none). The first
//! failed operation ends the cycle. The cycle ends in a power loss, a
//! process crash, or a process crash then a power loss of its image.
//!
//! Every write is synced, so after recovery the store must equal the model
//! of every acknowledged write, plus or minus the one write that failed
//! (it may or may not have reached the WAL). Reads before the cut must
//! never fail.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed. The existing crash suites
//! (`crash.rs`, `bg_crash.rs`, `compact_all_crash.rs`, ...) run at 200
//! seeds in the gate, as acceptance 3 asks.

mod table_cache_util;

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const MAX_OPEN: usize = 4;
const KEYS: u64 = 600;
const CYCLES: u64 = 4;

fn options(mode: Background, cache: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 4 << 10;
    o.wal_segment_bytes = 16 << 10;
    o.block_bytes = 256;
    o.table_bytes = 1 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 1;
    o.level_base_bytes = 8 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = if cache { 16 << 10 } else { 0 };
    o.background = mode;
    o.sync_writes = true;
    o.max_open_files = Some(MAX_OPEN);
    o
}

fn key(i: u64) -> Vec<u8> {
    match i {
        0 => Vec::new(),
        1 => vec![0xFF; 8],
        _ => format!("r{i:04}").into_bytes(),
    }
}

fn crash(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    match rng.below(3) {
        0 => fs.crash(CrashKind::PowerLoss, rng),
        1 => fs.crash(CrashKind::Process, rng),
        _ => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// Whether the store equals `m` (full scan and every key's `get`).
fn equals(db: &Db, m: &Model) -> Result<(), String> {
    let got = db.scan(b"", None, usize::MAX).map_err(|e| e.to_string())?;
    let want = pairs(m);
    if got != want {
        return Err(format!("full scan: {}", diff(&got, &want)));
    }
    for i in 0..KEYS {
        let k = key(i);
        let g = db.get(&k).map_err(|e| e.to_string())?;
        if g.as_ref() != m.get(&k) {
            return Err(format!("get {}", show(&k)));
        }
    }
    Ok(())
}

fn crash_cycles(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0xC4A5);
    let mode = if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let cache = rng.chance(1, 2);
    let mut sim = SimFs::new();
    let mut model = Model::new();
    // The model with the failed write applied, if a write failed.
    let mut maybe: Option<Model> = None;
    let mut evicted = 0u64;
    for cycle in 0..CYCLES {
        let ctx = format!("{mode:?}, cache {cache}, cycle {cycle}");
        let fs = CapFs::new(Arc::new(sim.clone()), u64::MAX);
        let db = open(fs.arc(), options(mode, cache))
            .unwrap_or_else(|e| panic!("{ctx}: open after a crash: {e}"));
        // Recovery: the acknowledged writes, plus or minus the failed one.
        match (equals(&db, &model), maybe.take()) {
            (Ok(()), _) => {}
            (Err(e), Some(m)) => {
                if let Err(e2) = equals(&db, &m) {
                    panic!(
                        "{ctx}: recovered store is neither state: without the failed write: {e}; \
                         with it: {e2}"
                    );
                }
                model = m;
            }
            (Err(e), None) => panic!("{ctx}: recovered store differs from the model: {e}"),
        }
        let tables = table_count(&db) as u64;
        assert_eq!(
            db.check_table_cache()
                .unwrap_or_else(|e| panic!("{ctx}: check_table_cache after recovery: {e}")),
            tables,
            "{ctx}: check_table_cache visits every table"
        );

        if rng.chance(2, 3) {
            sim.cut_power_after(rng.below(400));
        }
        'ops: for op in 0..250 {
            match rng.below(12) {
                0..=5 => {
                    let n = 1 + rng.below(6);
                    let mut b = WriteBatch::new();
                    let mut next = model.clone();
                    for _ in 0..n {
                        let i = rng.below(KEYS);
                        if rng.chance(1, 5) {
                            b.delete(&key(i));
                            next.remove(&key(i));
                        } else {
                            let mut v = format!("{seed}/{cycle}/{op}/{i}/").into_bytes();
                            v.resize(20 + rng.below(120) as usize, b'z');
                            b.put(&key(i), &v);
                            next.insert(key(i), v);
                        }
                    }
                    if mode == Background::Manual {
                        // Make room so the write does not wait forever.
                        loop {
                            let s = db.shape();
                            let l0 = s.tables.first().copied().unwrap_or(0);
                            if s.imms < 1 && l0 < 4 {
                                break;
                            }
                            match db.run_background_once() {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(_) if sim.is_powered_off() => break 'ops,
                                Err(e) => panic!("{ctx}: background step: {e}"),
                            }
                        }
                    }
                    match db.write(&b, true) {
                        Ok(_) => model = next,
                        Err(e) => {
                            assert!(
                                sim.is_powered_off(),
                                "{ctx}: write failed with power on: {e}"
                            );
                            maybe = Some(next);
                            break 'ops;
                        }
                    }
                }
                6..=7 => {
                    let k = key(rng.below(KEYS));
                    let got = db
                        .get(&k)
                        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(&k)));
                    assert_eq!(got.as_ref(), model.get(&k), "{ctx}: get {}", show(&k));
                }
                8 => {
                    let start = key(rng.below(KEYS));
                    let limit = 1 + rng.below(300) as usize;
                    let got = db
                        .scan(&start, None, limit)
                        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
                    let want = model_scan(&model, &start, None, limit);
                    if got != want {
                        panic!("{ctx}: scan: {}", diff(&got, &want));
                    }
                }
                9 => match db.run_background_once() {
                    Ok(_) => {}
                    Err(_) if sim.is_powered_off() => break 'ops,
                    Err(e) => panic!("{ctx}: background step: {e}"),
                },
                10 => match db.flush() {
                    Ok(()) => {}
                    Err(_) if sim.is_powered_off() => break 'ops,
                    Err(e) => panic!("{ctx}: flush: {e}"),
                },
                _ => match db.compact() {
                    Ok(()) => {}
                    Err(_) if sim.is_powered_off() => break 'ops,
                    Err(e) => panic!("{ctx}: compact: {e}"),
                },
            }
        }
        evicted += db.table_cache_stats().evicted;
        drop(db);
        sim = crash(&sim, &mut rng);
    }

    // A last recovery.
    let fs = CapFs::new(Arc::new(sim.clone()), u64::MAX);
    let db = open(fs.arc(), options(mode, cache)).unwrap_or_else(|e| panic!("final open: {e}"));
    if let Err(e) = equals(&db, &model) {
        let m = maybe.unwrap_or_else(|| panic!("final recovery differs from the model: {e}"));
        equals(&db, &m).unwrap_or_else(|e2| {
            panic!("final recovery is neither state: {e}; with the failed write: {e2}")
        });
    }
    db.close().unwrap();
    assert!(
        evicted > 0,
        "fixture: the table cache never evicted in {CYCLES} cycles"
    );
}

#[test]
fn crash_cycles_with_max_open_files_4() {
    for_each_seed(
        "crash_cycles_with_max_open_files_4",
        "GLUON_CRASH_SEEDS",
        "GLUON_CRASH_SEED",
        20,
        crash_cycles,
    );
}
