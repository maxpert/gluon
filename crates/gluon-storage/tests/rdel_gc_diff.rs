//! Slice 049e §5.4 (`the design notes`; design 05
//! §6.2 to §6.5): the **differential with space**.
//!
//! Per seed, 049d's op mix (`rdel_e2e_diff`): puts, point deletes and
//! range deletes (bounded, unbounded, nested, touching), snapshots taken
//! and dropped, flushes, `compact`, `Manual` steps, `compact_all`, memtable
//! switches, `max_open_files = 4` and a small metadata share. Every read
//! path at the latest state and at every live snapshot equals the model
//! (`rdel_e2e_util::check`).
//!
//! **Space**, after each `compact_all` (everything in one level, the
//! bottom; each follows a marker put, see `marker`, so it rewrites every
//! table), with `oldest` the oldest live snapshot or the last sequence:
//! - the tables' versions (read back with `Table2::iter`) equal §2.1's
//!   kept set at `oldest` (`rdel_gc_util::kept_set`), and their `entries`
//!   sum to `kept_by_gc(oldest, true)`: no covered version remains that no
//!   reader needs, and every version a snapshot needs remains;
//! - the outputs' sections equal `expected_gc` of every range op at
//!   `oldest` with nothing beneath (each output's piece, clipped at the
//!   cuts): a tombstone above `oldest` is still there, every floor at or
//!   below it is gone;
//! - with no snapshot, `range_del_stats().tables` is empty.
//!
//! The kept set is exact for these stores: flushes drop only shadowed
//! versions at or below the `oldest` of their time (slice 022), and
//! `oldest` never falls (a new snapshot is at the visible sequence).
//!
//! **Concurrency:** one writer, 4 readers and the background compacting
//! (`Threads`), no sleeps. Each reader takes `S` and checks `get_at` and a
//! 16-key `scan_at` against the model at `S` (waiting on a condition until
//! the model holds every write up to `S`). At the end, with the readers
//! gone, `compact_all` and the space checks with no snapshot.
//!
//! Seeds: `GLUON_RDEL_SEEDS` (default 50; a fifth in debug builds),
//! `GLUON_RDEL_SEED=n` replays one. A failure names its seed, the step, the
//! key, `S` and the read path, or the table.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_diff`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::{Db, Options, Snapshot};

use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::*;
use rdel_gc_util as gc;

const STEPS: u64 = 300;
const MAX_SNAPSHOTS: usize = 3;

fn seeds_default() -> Vec<u64> {
    seeds_or(if cfg!(debug_assertions) { 10 } else { 50 })
}

/// As `rdel_e2e_diff`: `Inline` or `Manual`; `max_open_files = 4`; a
/// small metadata share; small memtables, tables and levels; the block
/// cache off, small or 1 MiB.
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

/// The space checks after a `compact_all` (module docs). `snaps` are the
/// live snapshots.
fn space(fs: &SimFs, db: &Db, m: &Model, snaps: &[Snapshot], ctx: &str) {
    let oldest = snaps.iter().map(Snapshot::seq).min().unwrap_or(m.last);
    let ctx = format!(
        "{ctx}: space after compact_all (oldest {oldest}, {} snapshots)",
        snaps.len()
    );
    let tables = disk::tables(fs);
    let levels: std::collections::BTreeSet<usize> = tables.iter().map(|(l, _)| *l).collect();
    assert!(
        levels.len() <= 1,
        "{ctx}: fixture: compact_all leaves one level, not {levels:?}"
    );
    let want = gc::kept_set(m, oldest, true);
    let got = gc::store_versions(fs);
    if got != want {
        let mut diff = Vec::new();
        for k in want.keys().chain(got.keys()) {
            let (g, w) = (got.get(k), want.get(k));
            if g != w {
                diff.push(format!(
                    "{}: got {g:?}, want {w:?} (gc {})",
                    show(k),
                    gc::gc_of(m, k, oldest)
                ));
            }
        }
        diff.dedup();
        panic!(
            "{ctx}: the tables' versions against §2.1's kept set; {} keys differ, first: {}",
            diff.len(),
            diff.iter().take(8).cloned().collect::<Vec<_>>().join("; ")
        );
    }
    assert_eq!(
        gc::entries(fs),
        gc::kept_by_gc(m, oldest, true),
        "{ctx}: the manifest's entries"
    );
    let outs: Vec<TableMeta> = tables.into_iter().map(|(_, t)| t).collect();
    let want = gc::expected_bottom(&gc::model_tombs(m, 0), oldest);
    gc::check_sections(fs, &outs, &want, &ctx);
    if snaps.is_empty() {
        gc::no_fragments(db, &ctx);
    }
}

/// The key put before every `compact_all` whose space is checked (round 1
/// ruling 1). Outside the universe's keys.
const MARKER: &[u8] = b"zz-marker";

/// Puts [`MARKER`] (a new value each time) through the model, right
/// before a `compact_all`, which seals and flushes it to L0 under its
/// floor: its first step then takes every table of the level below, and
/// so on down, so every table is rewritten at the current `oldest`. With
/// the store already in one level and nothing in L0, `compact_all` runs
/// no job (`Core::compact_all` never picks the deepest level unless it
/// must move down) and the GC a dropped snapshot allows waits; that case
/// is out of scope (§9). No `flush()` first: in `Inline` and `Manual`
/// modes its triggered compactions could take the marker's table out of
/// L0 with only the tables it overlaps. The marker is a key of the model
/// like any other, so the space and read checks account for it.
fn marker(db: &Db, m: &mut Model, ctx: &str) {
    let v = format!("m{}", m.last).into_bytes();
    write(db, m, &[Op::Put(MARKER.to_vec(), v)], false, ctx);
}

fn run_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049e_d1ff);
    let o = options(&mut rng);
    let manual = o.background == Background::Manual;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, &format!("seed {seed}"));
    let u = ops::universe(&mut rng);
    let mut m = Model::default();
    let mut snaps: Vec<Snapshot> = Vec::new();
    let mut compactions = 0;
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
            87..=89 => {
                marker(&db, &mut m, &ctx);
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
                compactions += 1;
                space(&fs, &db, &m, &snaps, &ctx);
            }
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
    let ctx = format!("seed {seed}: end ({compactions} compact_all during the run)");
    check::full(&db, &m, At::latest(&db), &ctx);
    for s in &snaps {
        check::full(&db, &m, At::snap(s), &ctx);
    }
    // With the snapshots held, then with none.
    marker(&db, &mut m, &ctx);
    db.compact_all().unwrap();
    space(&fs, &db, &m, &snaps, &format!("{ctx}: snapshots held"));
    for s in &snaps {
        check::full(&db, &m, At::snap(s), &format!("{ctx}: snapshots held"));
    }
    drop(snaps);
    marker(&db, &mut m, &ctx);
    db.compact_all().unwrap();
    space(&fs, &db, &m, &[], &format!("{ctx}: no snapshot"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: no snapshot"));
    drop(db);
    let db = open_ok(&fs, &o, &format!("{ctx}: reopen"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: reopened"));
}

/// §5.4: every read path equals the model at every step and live
/// snapshot, and the space checks hold after every `compact_all`.
#[test]
fn gc_every_read_path_and_space() {
    for_each_seed(
        "gc_every_read_path_and_space",
        "GLUON_RDEL_SEED",
        &seeds_default(),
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
    let mut rng = SimRng::new(seed ^ (id << 32) ^ 0x049e_cc00);
    let mut reads = 0;
    while !sh.done.load(Ordering::Acquire) || reads < 50 {
        let k = check::probe(&mut rng, u);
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
        reads += 1;
    }
    reads
}

fn run_concurrent(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049e_c0c0);
    let mut o = small(Background::Threads);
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
                let mut rng = SimRng::new(seed ^ 0x049e_3333);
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
    let mut m = sh.model.lock().unwrap().clone();
    let ctx = format!("seed {seed}: end");
    check::full(&db, &m, At::latest(&db), &ctx);
    // The background may already have merged the store into one level
    // while the readers' snapshots were held: the marker makes this
    // `compact_all` rewrite every table.
    marker(&db, &mut m, &ctx);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    gc::no_fragments(&db, &format!("{ctx}: after compact_all, no snapshot"));
    check::full(
        &db,
        &m,
        At::latest(&db),
        &format!("{ctx}: after compact_all"),
    );
    // The manifest is read with the store closed: no job appends to it.
    let db = Arc::try_unwrap(db).unwrap_or_else(|_| panic!("{ctx}: the store is still shared"));
    drop(db);
    let mut oi = o.clone();
    oi.background = Background::Inline;
    let db = open_ok(&fs, &oi, &ctx);
    space(&fs, &db, &m, &[], &format!("{ctx}: reopened"));
}

/// §5.4 concurrency: one writer, 4 readers, the background compacting.
#[test]
fn gc_one_writer_four_readers() {
    for_each_seed(
        "gc_one_writer_four_readers",
        "GLUON_RDEL_SEED",
        &seeds_or(6),
        run_concurrent,
    );
}
