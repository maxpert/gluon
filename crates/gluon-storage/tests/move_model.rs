//! Table moves against a model: random puts, deletes, range deletes, flushes,
//! compaction steps, `compact_all` calls, snapshots, reopens and power losses
//! on small levels, where compactions move some tables and rewrite others.
//!
//! - Every read (forward and backward scans, scans and gets at a snapshot)
//!   gives what a `BTreeMap` holds, also after a reopen, a power loss and both
//!   kinds of repair.
//! - `compact_all` leaves one level with nothing to clean up, moved tables or
//!   not, and a second call writes nothing.
//! - `compact_all` returns while the caller holds an iterator and a snapshot,
//!   and runs beside a writer, a reader and the background threads.
//!
//! `GLUON_MOVE_MODEL_SEEDS` sets the number of seeds; `GLUON_MOVE_MODEL_SEED`
//! replays one. A seed fixes every call in the manual and inline tests; the
//! test with threads fixes only the writer's calls.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use bg_util::{Model, assert_db_eq, seeds, within};
use compact_all_util::{check_sorted_disjoint, dir, level_entries, non_empty, sim};
use flush_drop_util::manifest;
use gluon_storage::compress::Codec;
use gluon_storage::db::{Background, IterOptions};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options, Snapshot};

const SEEDS: &str = "GLUON_MOVE_MODEL_SEEDS";
const SEED: &str = "GLUON_MOVE_MODEL_SEED";
const DEFAULT_SEEDS: u64 = 4;

/// Keys a run draws from.
const N: u64 = 1200;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

/// Tiny tables and levels, so that a few hundred keys fill several levels; the
/// level sizes and the bottom codec vary. An inline store flushes and compacts
/// only in a write that finds the memtable full, so its memtable is tiny too.
fn opts(rng: &mut SimRng, mode: Background, lean: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = match mode {
        Background::Inline => 8 << 10,
        _ => 1 << 20,
    };
    o.table_bytes = 4 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 1000;
    // A merge of that many tables has a large reserve.
    o.memory_budget = 512 << 20;
    o.level_base_bytes = [6 << 10, 16 << 10, 40 << 10][rng.below(3) as usize];
    o.level_multiplier = 2 + rng.below(3);
    o.lean_pages = lean;
    o.sync_writes = true;
    o.background = mode;
    o.reserve_bytes = Some(0);
    if rng.below(4) == 0 {
        o.compression.bottommost_codec = Some(Codec::None);
    }
    o
}

/// The store reads as `m`, and each snapshot as the model it was taken with.
fn reads_ok(db: &Db, snaps: &[(Snapshot, Model)], m: &Model, rng: &mut SimRng, ctx: &str) {
    assert_db_eq(db, m, &[], ctx);
    for (s, old) in snaps {
        let got: Model = db
            .scan_at(s, b"", None, usize::MAX)
            .unwrap()
            .into_iter()
            .collect();
        assert!(got == *old, "{ctx}: snapshot scan differs");
        for _ in 0..40 {
            let k = key(rng.below(N));
            assert_eq!(
                db.get_at(s, &k).unwrap(),
                old.get(&k).cloned(),
                "{ctx}: get_at"
            );
        }
    }
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_last().unwrap();
    let mut back = Model::new();
    while it.valid() {
        back.insert(it.key().unwrap().to_vec(), it.value().unwrap().to_vec());
        it.prev().unwrap();
    }
    assert!(back == *m, "{ctx}: reverse scan differs");
}

/// Every level from L1 on that holds no range tombstone is sorted and disjoint.
fn shape_ok(fs: &Arc<dyn Fs>, ctx: &str) {
    let st = manifest(fs, dir());
    for (l, metas) in st.levels.iter().enumerate().skip(1) {
        if metas.iter().all(|m| m.rd.is_none()) {
            check_sorted_disjoint(metas, &format!("{ctx}: L{l}"));
        }
    }
}

/// What the stores of a run did.
#[derive(Debug, Default)]
struct Sums {
    tables_moved: u64,
    bytes_rewritten: u64,
    /// Writes that ran the flush and the compactions due after it.
    inline_writes: u64,
}

impl Sums {
    fn add(&mut self, db: &Db) {
        let st = db.stats();
        self.tables_moved += st.background.tables_moved;
        self.bytes_rewritten += st.background.compactions_total().bytes_written;
        self.inline_writes += st.stalls.inline_work.count;
    }
}

/// 260 random calls from `seed`, checked on the way and at the end; adds what
/// its stores did to `sums`.
fn run(seed: u64, mode: Background, sums: &mut Sums) {
    let mut rng = SimRng::new(0x5eed_0000 + seed);
    let lean = rng.below(4) != 0;
    let (mut raw, mut fs): (SimFs, Arc<dyn Fs>) = sim();
    let mut o = opts(&mut rng, mode, lean);
    let mut db = Db::open(fs.clone(), dir(), o.clone()).unwrap();
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    for step in 0..260u64 {
        let ctx = format!("seed {seed} {mode:?} lean {lean} step {step}");
        match rng.below(100) {
            0..=39 => {
                // A clustered run of puts, then usually a flush.
                let at = rng.below(N);
                let n = 1 + rng.below(60);
                for i in at..(at + n).min(N) {
                    let mut v = format!("s{step}-{i}-").into_bytes();
                    let r = 40 + rng.below(100) as usize;
                    v.resize_with(r, || rng.next_u64() as u8);
                    v.resize(r * 2, b'=');
                    db.put(&key(i), &v).unwrap();
                    m.insert(key(i), v);
                }
                if rng.below(3) != 0 {
                    db.flush().unwrap();
                }
            }
            40..=51 => {
                let at = rng.below(N);
                for i in at..(at + 1 + rng.below(20)).min(N) {
                    db.delete(&key(i)).unwrap();
                    m.remove(&key(i));
                }
                if rng.below(2) == 0 {
                    db.flush().unwrap();
                }
            }
            52..=57 => {
                let at = rng.below(N);
                let end = at + 1 + rng.below(80);
                db.delete_range(&key(at), Some(&key(end))).unwrap();
                for i in at..end {
                    m.remove(&key(i));
                }
                if rng.below(2) == 0 {
                    db.flush().unwrap();
                }
            }
            58..=75 => {
                for _ in 0..1 + rng.below(4) {
                    let _ = db.run_background_once().unwrap();
                }
            }
            76..=79 => db.compact().unwrap(),
            80..=84 => {
                if snaps.len() < 3 {
                    snaps.push((db.snapshot(), m.clone()));
                }
            }
            85..=89 => {
                if !snaps.is_empty() {
                    let i = rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
            }
            90..=94 => {
                let held = if rng.below(2) == 0 {
                    let mut it = db.iter(IterOptions::default()).unwrap();
                    it.seek_to_first().unwrap();
                    Some(it)
                } else {
                    None
                };
                db.compact_all().unwrap();
                drop(held);
                assert!(non_empty(&db.shape()).len() <= 1, "{ctx}: {:?}", db.shape());
                shape_ok(&fs, &ctx);
                if let Some(&l) = non_empty(&db.shape()).first()
                    && snaps.is_empty()
                {
                    let (e, metas) = level_entries(&fs, l);
                    assert!(metas.iter().all(|t| t.rd.is_none()), "{ctx}: rd left");
                    assert_eq!(e.len(), m.len(), "{ctx}: garbage left");
                    assert!(!lean || e.iter().all(|v| v.seq == 0), "{ctx}: a seq left");
                }
                // The first call's deferred deletions, then nothing.
                while db.run_background_once().unwrap() {}
                let ops = raw.mutating_ops();
                db.compact_all().unwrap();
                assert_eq!(raw.mutating_ops(), ops, "{ctx}: the second call wrote");
            }
            95..=96 => {
                let r = db.verify().unwrap();
                assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
            }
            _ => {
                snaps.clear();
                sums.add(&db);
                o = opts(&mut rng, mode, lean);
                if rng.below(2) == 0 {
                    db.close().unwrap();
                } else {
                    // Power loss: every write was synced.
                    raw.cut_power_after(rng.below(12));
                    for _ in 0..3 {
                        let _ = db.run_background_once();
                    }
                    drop(db);
                    raw = raw.crash(CrashKind::PowerLoss, &mut rng);
                    fs = Arc::new(raw.clone());
                }
                db =
                    Db::open(fs.clone(), dir(), o.clone()).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            }
        }
        if step % 6 == 0 {
            reads_ok(&db, &snaps, &m, &mut rng, &ctx);
            shape_ok(&fs, &ctx);
        }
    }
    let ctx = format!("seed {seed} {mode:?} lean {lean} end");
    reads_ok(&db, &snaps, &m, &mut rng, &ctx);
    snaps.clear();
    sums.add(&db);
    let r = db.verify().unwrap();
    assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
    db.close().unwrap();
    for rebuild in [false, true] {
        let img = raw.crash(CrashKind::Process, &mut SimRng::new(seed));
        let ifs: Arc<dyn Fs> = Arc::new(img);
        let mut how = RepairOptions::new(o.clone());
        how.rebuild_manifest = rebuild;
        repair(ifs.clone(), dir(), &how).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let db = Db::open(ifs, dir(), o.clone()).unwrap();
        assert_db_eq(&db, &m, &[], &format!("{ctx}: repaired, rebuild {rebuild}"));
    }
}

/// Runs every seed in `mode`. Over the default seeds, tables must have moved
/// and been rewritten, and in `Inline` mode writes must have done such work.
fn run_seeds(mode: Background) {
    let mut sums = Sums::default();
    let seeds = seeds(SEEDS, SEED, DEFAULT_SEEDS);
    for &seed in &seeds {
        run(seed, mode, &mut sums);
    }
    eprintln!("{mode:?}: {sums:?}");
    if seeds.len() as u64 >= DEFAULT_SEEDS {
        assert!(
            sums.tables_moved > 0 && sums.bytes_rewritten > 0,
            "{mode:?}: {sums:?}"
        );
        assert_eq!(
            sums.inline_writes > 0,
            mode == Background::Inline,
            "{mode:?}: {sums:?}"
        );
    }
}

/// The test runs each background step itself.
#[test]
fn random_calls_match_the_model_with_manual_steps() {
    run_seeds(Background::Manual);
}

/// A write that finds the memtable full runs the steps that are due.
#[test]
fn random_calls_match_the_model_with_inline_steps() {
    run_seeds(Background::Inline);
}

/// A user's iterator and snapshot, held by the calling thread, over unsettled
/// tables in the bottom level: `compact_all` must return.
#[test]
fn held_readers_do_not_block_compact_all() {
    for mode in [Background::Manual, Background::Inline, Background::Threads] {
        within(
            "compact_all with held readers",
            Duration::from_secs(60),
            move || {
                let (_, fs) = sim();
                let mut o = Options::default();
                o.table_bytes = 4 << 10;
                o.level_base_bytes = 2 << 10;
                o.level_multiplier = 1000;
                o.background = mode;
                o.reserve_bytes = Some(0);
                let db = Db::open(fs.clone(), dir(), o).unwrap();
                let mut rng = SimRng::new(1);
                let mut fill = |lo: u64, hi: u64| {
                    for i in lo..hi {
                        let mut v = vec![0u8; 200];
                        v.fill_with(|| rng.next_u64() as u8);
                        db.put(&key(i), &v).unwrap();
                    }
                };
                fill(500, 700);
                db.compact_all().unwrap();
                fill(0, 200);
                db.flush().unwrap();
                db.compact().unwrap();
                let (e, _) = level_entries(&fs, 2);
                assert!(e.iter().any(|v| v.seq != 0), "{mode:?}: fixture");
                let snap = db.snapshot();
                let mut it = db.iter(IterOptions::default().snapshot(&snap)).unwrap();
                it.seek_to_first().unwrap();
                db.compact_all().unwrap();
                let (e, _) = level_entries(&fs, 2);
                assert!(e.iter().all(|v| v.seq == 0), "{mode:?}: settled");
                let mut n = 0;
                while it.valid() {
                    n += 1;
                    it.next().unwrap();
                }
                assert_eq!(n, 400);
            },
        );
    }
}

/// Threads: a writer, a reader with iterators and snapshots, and `compact_all`
/// calls beside the background steps.
#[test]
fn threads_with_compact_all() {
    for seed in seeds(SEEDS, SEED, 2) {
        within("threads", Duration::from_secs(60), move || {
            let (_, fs) = sim();
            let mut rng = SimRng::new(0xabc0 + seed);
            let mut o = opts(&mut rng, Background::Threads, true);
            o.memtable_bytes = 64 << 10;
            o.l0_stop_trigger = 6;
            let db = Db::open(fs.clone(), dir(), o.clone()).unwrap();
            let stop = AtomicBool::new(false);
            let calls = AtomicU64::new(0);
            let m = std::thread::scope(|s| {
                let (db, stop, calls) = (&db, &stop, &calls);
                s.spawn(move || {
                    while !stop.load(Relaxed) {
                        db.compact_all().unwrap();
                        calls.fetch_add(1, Relaxed);
                    }
                });
                s.spawn(move || {
                    while !stop.load(Relaxed) {
                        let snap = db.snapshot();
                        let a = db.scan_at(&snap, b"", None, usize::MAX).unwrap();
                        let mut it = db.iter(IterOptions::default().snapshot(&snap)).unwrap();
                        it.seek_to_first().unwrap();
                        let mut b = Vec::new();
                        while it.valid() {
                            b.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                            it.next().unwrap();
                        }
                        assert!(a == b, "a snapshot read twice differs");
                    }
                });
                let mut m = Model::new();
                for step in 0..400u64 {
                    let at = rng.below(N);
                    match rng.below(10) {
                        0 => {
                            db.delete_range(&key(at), Some(&key(at + 30))).unwrap();
                            for i in at..at + 30 {
                                m.remove(&key(i));
                            }
                        }
                        1 | 2 => {
                            db.delete(&key(at)).unwrap();
                            m.remove(&key(at));
                        }
                        _ => {
                            for i in at..(at + 30).min(N) {
                                let mut v = vec![0u8; 120];
                                v.fill_with(|| rng.next_u64() as u8);
                                db.put(&key(i), &v).unwrap();
                                m.insert(key(i), v);
                            }
                        }
                    }
                    if step % 40 == 0 {
                        assert_db_eq(db, &m, &[], "threads");
                    }
                }
                stop.store(true, Relaxed);
                m
            });
            db.compact_all().unwrap();
            assert_db_eq(&db, &m, &[], "threads, end");
            let l = non_empty(&db.shape());
            assert_eq!(l.len(), 1, "{:?}", db.shape());
            let (e, _) = level_entries(&fs, l[0]);
            assert_eq!(e.len(), m.len(), "garbage left");
            assert!(e.iter().all(|v| v.seq == 0), "a seq left");
            eprintln!(
                "threads: {} moved, {} compact_all calls",
                db.stats().background.tables_moved,
                calls.load(Relaxed)
            );
            assert!(db.verify().unwrap().is_clean());
        });
    }
}
