//! Slice 059 §3 test 7 (`the design notes`): `verify`
//! runs while writers, flushes and compactions run (`Background::Threads`)
//! and reports no problem and no missing table, across seeds.
//!
//! Per seed: two writer threads (puts of mixed sizes, range deletes,
//! flushes, a compaction each) and one verifier thread that calls `verify`
//! until the writers are done and at least three times. Every report must
//! be clean; the verifies must have seen tables (so a `verify` that checks
//! nothing fails); and a final `verify` after the writers is clean.
//!
//! `GLUON_VERIFY_SEEDS` (default 4, at most 20 without approval) sets the
//! seed count, `GLUON_VERIFY_SEED=s` replays one. Every failure names its
//! seed. No sleeps: the verifier loops on an atomic flag.

mod audit_util;
mod verify_util;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

use verify_util::{fill, seeds, show};

const OPS: u64 = 1_500;
const KEYS: u64 = 4_000;

fn copts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 256 << 10;
    o.wal_segment_bytes = 256 << 10;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 20;
    o.level_multiplier = 4;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Threads;
    o
}

fn k(i: u64) -> Vec<u8> {
    format!("c{i:010}").into_bytes()
}

fn writer(db: &Db, seed: u64, w: u64) {
    let mut r = SimRng::new(seed.wrapping_mul(1_000_003) ^ (w + 1));
    for n in 0..OPS {
        let i = r.below(KEYS);
        let len = match r.below(100) {
            0 => 70_000,
            1..=9 => 3_000,
            _ => 100 + r.below(400) as usize,
        };
        let mut b = WriteBatch::new();
        b.put(&k(i), &fill(r.next_u64(), len));
        db.write(&b, n % 64 == 0)
            .unwrap_or_else(|e| panic!("seed {seed}: writer {w}: write {n}: {e}"));
        if n % 150 == 75 {
            let s = r.below(KEYS - 20);
            db.delete_range(&k(s), Some(&k(s + 1 + r.below(19))))
                .unwrap_or_else(|e| panic!("seed {seed}: writer {w}: delete_range: {e}"));
        }
        if n % 400 == 200 {
            db.flush()
                .unwrap_or_else(|e| panic!("seed {seed}: writer {w}: flush: {e}"));
        }
        if n == OPS / 2 {
            db.compact()
                .unwrap_or_else(|e| panic!("seed {seed}: writer {w}: compact: {e}"));
        }
    }
}

fn run_seed(seed: u64) {
    let fs = SimFs::new();
    let fs_arc: Arc<dyn Fs> = Arc::new(fs.clone());
    let db = Db::open(fs_arc, Path::new("/db"), copts())
        .unwrap_or_else(|e| panic!("seed {seed}: open: {e}"));
    let done = AtomicBool::new(false);
    let verifies = AtomicU64::new(0);
    let with_tables = AtomicU64::new(0);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    thread::scope(|s| {
        let v = s.spawn(|| {
            let mut n = 0u64;
            loop {
                let finished = done.load(Ordering::Acquire);
                match db.verify() {
                    Ok(r) => {
                        if !r.is_clean() || !r.problems.is_empty() || r.problems_total != 0 {
                            failures
                                .lock()
                                .unwrap()
                                .push(format!("seed {seed}: verify {n}: {}", show(&r)));
                        }
                        if r.tables > 0 && r.pages > 0 {
                            with_tables.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(e) => failures
                        .lock()
                        .unwrap()
                        .push(format!("seed {seed}: verify {n}: Err {e}")),
                }
                n += 1;
                if finished && n >= 3 {
                    break;
                }
            }
            verifies.store(n, Ordering::Relaxed);
        });
        let ws: Vec<_> = (0..2u64)
            .map(|w| {
                let db = &db;
                s.spawn(move || writer(db, seed, w))
            })
            .collect();
        for w in ws {
            w.join().expect("a writer panicked");
        }
        done.store(true, Ordering::Release);
        v.join().expect("the verifier panicked");
    });
    let failures = failures.into_inner().unwrap();
    assert!(failures.is_empty(), "{failures:#?}");
    let n = verifies.load(Ordering::Relaxed);
    assert!(
        with_tables.load(Ordering::Relaxed) > 0,
        "seed {seed}: none of {n} verifies saw a table (shape {:?})",
        db.shape()
    );
    db.flush()
        .unwrap_or_else(|e| panic!("seed {seed}: final flush: {e}"));
    db.compact()
        .unwrap_or_else(|e| panic!("seed {seed}: final compact: {e}"));
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("seed {seed}: final verify: {e}"));
    assert!(r.is_clean(), "seed {seed}: final verify; {}", show(&r));
    assert!(
        r.tables > 0 && r.pages > 0,
        "seed {seed}: the final verify checked no table; {}",
        show(&r)
    );
    db.close()
        .unwrap_or_else(|e| panic!("seed {seed}: close: {e}"));
}

#[test]
fn verify_during_writes_flushes_and_compactions() {
    for seed in seeds(4) {
        run_seed(seed);
    }
}
