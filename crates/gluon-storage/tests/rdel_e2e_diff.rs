//! Slice 049d §4.2 (`the design notes`):
//! the **differential** test of every read path against the model, with
//! range deletes.
//!
//! Per seed, a random workload:
//! - puts, point deletes and range deletes — bounded and unbounded,
//!   nested, touching, single-key, with an empty start — alone and mixed
//!   in batches;
//! - snapshots taken and dropped;
//! - flushes, compactions (`compact`, `Manual` steps), `compact_all`, and
//!   memtable switches (small memtables);
//! - `max_open_files = 4` and a small metadata share, so tables are
//!   evicted and loaded as shells.
//!
//! After every step, `get` of probe keys at the latest sequence; every
//! second step, every read path at the latest state (`get`, `multi_get`,
//! `scan` with random bounds and limits, `DbIter` forward and reverse whole
//! walks with random bounds, and a random walk with direction switches,
//! `seek`, `seek_for_prev`, `seek_to_first` and `seek_to_last`); every
//! sixth step the same at every live snapshot (`get_at`, `scan_at`,
//! `DbIter` at the snapshot). Reverse must equal reversed forward (§5.6).
//!
//! **Concurrency:** one writer and 4 readers, no sleeps. Each reader takes
//! a snapshot `S`, waits (on a condition) until the model holds every
//! write up to `S`, and checks `get_at` and a 16-key `scan_at` against the
//! model at `S`; and a plain `get` against the model at some sequence
//! between the visible sequences loaded before and after it.
//!
//! Seeds: `GLUON_RDEL_SEEDS` (default 50; Medium 1,000),
//! `GLUON_RDEL_SEED=n` replays one. A failure names its seed, the step,
//! the key, `S` and the read path.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_diff`.

mod rdel_e2e_util;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, Snapshot};

use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::*;

const STEPS: u64 = 300;
const MAX_SNAPSHOTS: usize = 3;

/// The seed's options: `Inline` or `Manual`; `max_open_files = 4`; a
/// small metadata share (shells, evictions); small memtables, tables and
/// levels; the block cache off, small or 1 MiB.
fn options(rng: &mut SimRng) -> Options {
    let mode = if rng.chance(1, 2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let mut o = small(mode);
    o.memtable_bytes = 16 << 10;
    o.table_bytes = 8 << 10;
    o.level_base_bytes = 32 << 10;
    o.l0_compaction_trigger = 2 + rng.below(3) as usize;
    o.max_open_files = Some(4);
    o.metadata_limit = Some(match rng.below(3) {
        0 => 1,
        1 => 64 << 10,
        _ => 1 << 20,
    });
    o.block_cache_bytes = match rng.below(3) {
        0 => 0,
        1 => 8 * 4096,
        _ => 1 << 20,
    };
    o
}

fn run_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049d_d1ff);
    let o = options(&mut rng);
    let manual = o.background == Background::Manual;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, &format!("seed {seed}"));
    let u = ops::universe(&mut rng);
    let mut m = Model::default();
    let mut snaps: Vec<Snapshot> = Vec::new();
    for i in 0..STEPS {
        let ctx = format!("seed {seed} step {i} ({:?})", o.background);
        match rng.below(100) {
            0..=59 => {
                let b = ops::batch(&mut rng, &u, &m, 25, 4, i);
                write(&db, &mut m, &b, false, &ctx);
            }
            60..=69 => {
                let r = ops::range(&mut rng, &u, &m);
                write(&db, &mut m, &[r], false, &ctx);
            }
            70..=75 => {
                if snaps.len() >= MAX_SNAPSHOTS || (!snaps.is_empty() && rng.chance(1, 3)) {
                    let j = rng.below(snaps.len() as u64) as usize;
                    snaps.remove(j);
                } else {
                    snaps.push(db.snapshot());
                }
            }
            76..=81 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            82..=86 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            87..=88 => db
                .compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}")),
            _ => {
                if manual {
                    for _ in 0..1 + rng.below(3) {
                        db.run_background_once()
                            .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"));
                    }
                } else {
                    // A memtable switch through a large batch.
                    let ops: Vec<Op> = (0..40)
                        .map(|j| Op::Put(ops::pick(&mut rng, &u), ops::value(&mut rng, i * 64 + j)))
                        .collect();
                    write(&db, &mut m, &ops, false, &ctx);
                }
            }
        }
        relieve(&db, &o, &ctx);
        let probes: Vec<Vec<u8>> = (0..8).map(|_| check::probe(&mut rng, &u)).collect();
        check::gets(&db, &m, At::latest(&db), &probes, &ctx);
        if i.is_multiple_of(2) {
            check::all(&db, &m, At::latest(&db), &u, &mut rng, &ctx);
        }
        if i % 6 == 0 {
            for s in &snaps {
                check::all(&db, &m, At::snap(s), &u, &mut rng, &ctx);
            }
        }
    }
    let ctx = format!("seed {seed}: end");
    check::full(&db, &m, At::latest(&db), &ctx);
    for s in &snaps {
        check::full(&db, &m, At::snap(s), &ctx);
    }
    drop(snaps);
    db.compact_all().unwrap();
    check::full(
        &db,
        &m,
        At::latest(&db),
        &format!("{ctx}: after compact_all"),
    );
}

/// §4.2: every read path equals the model, at every step and every live
/// snapshot.
#[test]
fn every_read_path_matches_the_model() {
    for_each_seed(
        "every_read_path_matches_the_model",
        "GLUON_RDEL_SEED",
        &seeds(),
        run_seed,
    );
}

// ---------------------------------------------------------------------------
// Concurrency

struct Shared {
    model: Mutex<Model>,
    grew: Condvar,
    done: AtomicBool,
}

impl Shared {
    /// The model once it holds every write up to `s`.
    fn at_least(&self, s: Seq) -> std::sync::MutexGuard<'_, Model> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        while m.last < s {
            assert!(
                !self.done.load(Ordering::Acquire),
                "the writer ended before the model reached S={s} (it failed)"
            );
            m = self.grew.wait(m).unwrap_or_else(|e| e.into_inner());
        }
        m
    }
}

fn reader(db: &Db, sh: &Shared, u: &[Vec<u8>], seed: u64, id: u64) -> u64 {
    let mut rng = SimRng::new(seed ^ (id << 32) ^ 0x049d_cc00);
    let mut reads = 0;
    while !sh.done.load(Ordering::Acquire) || reads < 50 {
        let k = check::probe(&mut rng, u);
        // At a snapshot: exact.
        let snap = db.snapshot();
        let s = snap.seq();
        let lo = check::probe(&mut rng, u);
        let got_get = db.get_at(&snap, &k).unwrap_or_else(|e| {
            panic!(
                "seed {seed} reader {id}: get_at({}) at S={s}: {e}",
                show(&k)
            )
        });
        let got_scan = db
            .scan_at(&snap, &lo, None, 16)
            .unwrap_or_else(|e| panic!("seed {seed} reader {id}: scan_at at S={s}: {e}"));
        {
            let m = sh.at_least(s);
            let want = m.get(&k, s);
            assert!(
                got_get == want,
                "seed {seed} reader {id}: get_at({}) at S={s}: got {:?}, want {:?}",
                show(&k),
                got_get.as_deref().map(show),
                want.as_deref().map(show)
            );
            check::assert_pairs(
                &got_scan,
                &m.scan(s, &lo, None, 16),
                &format!(
                    "seed {seed} reader {id}: scan_at({}, None, 16) at S={s}",
                    show(&lo)
                ),
            );
        }
        drop(snap);
        // The latest: some sequence between the loads before and after.
        let s1 = visible(db);
        let got = db
            .get(&k)
            .unwrap_or_else(|e| panic!("seed {seed} reader {id}: get({}): {e}", show(&k)));
        let s2 = visible(db);
        if s2 - s1 <= 64 {
            let m = sh.at_least(s2);
            assert!(
                (s1..=s2).any(|s| m.get(&k, s) == got),
                "seed {seed} reader {id}: get({}) = {:?} is the model at no S in {s1}..={s2}",
                show(&k),
                got.as_deref().map(show)
            );
        }
        reads += 1;
    }
    reads
}

fn run_concurrent(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049d_c0c0);
    let mut o = small(if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Threads
    });
    o.memtable_bytes = 16 << 10;
    o.table_bytes = 8 << 10;
    o.level_base_bytes = 32 << 10;
    o.l0_compaction_trigger = 2;
    let fs = SimFs::new();
    let db = Arc::new(open_ok(&fs, &o, &format!("seed {seed}")));
    let u = Arc::new(ops::universe(&mut rng));
    let sh = Arc::new(Shared {
        model: Mutex::new(Model::default()),
        grew: Condvar::new(),
        done: AtomicBool::new(false),
    });
    let readers: Vec<_> = (0..4)
        .map(|id| {
            let (db, sh, u) = (Arc::clone(&db), Arc::clone(&sh), Arc::clone(&u));
            thread::Builder::new()
                .name(format!("reader-{id}"))
                .spawn(move || reader(&db, &sh, &u, seed, id))
                .unwrap()
        })
        .collect();
    let writer = {
        let (db, sh, u) = (Arc::clone(&db), Arc::clone(&sh), Arc::clone(&u));
        thread::Builder::new()
            .name("writer".into())
            .spawn(move || {
                let mut rng = SimRng::new(seed ^ 0x049d_3333);
                // Ends the readers' waits if this thread panics.
                struct Done(Arc<Shared>);
                impl Drop for Done {
                    fn drop(&mut self) {
                        self.0.done.store(true, Ordering::Release);
                        self.0.grew.notify_all();
                    }
                }
                let _done = Done(Arc::clone(&sh));
                for i in 0..400u64 {
                    let ops = {
                        let m = sh.model.lock().unwrap();
                        ops::batch(&mut rng, &u, &m, 30, 3, i)
                    };
                    let last = db
                        .write(&batch(&ops), false)
                        .unwrap_or_else(|e| panic!("seed {seed} writer {i}: {ops:?}: {e}"));
                    {
                        let mut m = sh.model.lock().unwrap();
                        m.apply_batch(&ops, last);
                    }
                    sh.grew.notify_all();
                    if i % 50 == 49 {
                        db.flush()
                            .unwrap_or_else(|e| panic!("seed {seed} writer {i}: flush: {e}"));
                    }
                }
                sh.done.store(true, Ordering::Release);
                sh.grew.notify_all();
            })
            .unwrap()
    };
    let w = writer.join();
    sh.done.store(true, Ordering::Release);
    sh.grew.notify_all();
    let rs: Vec<_> = readers.into_iter().map(|r| r.join()).collect();
    if let Err(e) = w {
        panic!("writer: {}", panic_text(&*e));
    }
    for (id, r) in rs.into_iter().enumerate() {
        if let Err(e) = r {
            panic!("reader {id}: {}", panic_text(&*e));
        }
    }
    let m = sh.model.lock().unwrap();
    check::full(&db, &m, At::latest(&db), &format!("seed {seed}: end"));
}

/// §4.2 concurrency: one writer and 4 readers, with no sleeps.
#[test]
fn one_writer_four_readers() {
    for_each_seed(
        "one_writer_four_readers",
        "GLUON_RDEL_SEED",
        &seeds_or(6),
        run_concurrent,
    );
}
