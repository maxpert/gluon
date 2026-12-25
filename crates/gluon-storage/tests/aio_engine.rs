//! The adaptive I/O gate inside a store: results, liveness, table bytes and determinism.
//!
//! **Results unchanged.** 8 threads mix `get`, `multi_get` and scans with 1 writer and background
//! flushes and compactions (`Threads`), on `SimFs` with the Mac device and on the RAM disk
//! (`StdFs::uncached()` under `TMPDIR`). Results equal the model in adaptive mode, with
//! `adaptive_io = false`, at `force_limits(T = 1, B = 1)` (`Db::force_io_limits`), at a live gap
//! forced to 0 and to 63, and on a `SimFs` with no device (static, no clock). Readers check the
//! immutable set A exactly (gets, multi-gets, scans) and every version of the writer's set B they
//! see ([`check_b`]); the end state is checked whole. After each run nothing is in flight or waiting
//! (quiescence).
//!
//! **No deadlock.** At `force_limits(1, 1)` with `l0_stop_trigger` 2 and `max_imms` 1, writers
//! stall on background work and the run completes; the stall promoted background ops. `close` and
//! `drop` with busy workers return. A `get` whose table read fails releases its permit. A hang
//! guard (`recv_timeout`, never a sleep) fails a run that does not finish within
//! `GLUON_AIO_HANG_SECS` (default 60).
//!
//! **Bytes and determinism** (`SimFs`, `Background::Manual`).
//! - Adaptive and static mode write byte-identical tables; so does a run
//!   with the live gap forced to 32 (the `RFollowsGap` canary's targets).
//!   A run whose *option* `read_gap_pages` is 32 writes other bytes, so
//!   the comparison can see `R`.
//! - The same seed gives the same `IoRound` trace and the same table
//!   reads (logged under the store).
//! - Stats: foreground and background ops sum to the gated ops a
//!   `CountingFs` under the store saw; gets count as foreground only,
//!   `run_background_once` as background only, and puts touch no table
//!   (their WAL and manifest ops are the ungated ones).
//! - Classes: `run_background_once` promotes nothing; inline flushes
//!   (`Background::Inline`, the writer waits on them) are promoted.
//!
//! # Choices these tests make
//!
//! - The limits are forced through `Db::force_io_limits` and the live gap through
//!   `Db::force_io_gap`, both hidden test hooks.
//! - The ungated ops are bounded, not pinned: at least the WAL syncs of synced puts, at most every
//!   read, append, flush and sync of files that are not tables. So the tests do not depend on
//!   whether an append counts as an op.
//! - `Db::flush`, `compact` and `compact_all` from a user thread are not classed by the gate (it
//!   classes the workers, `run_background_once` and inline steps); no test depends on their class.
//!
//! Run: `cargo test -p gluon-storage --release --test aio_engine`.
//! `GLUON_AIO_SEEDS` sets the seed count of the seeded tests (default 2);
//! `GLUON_AIO_SEED` replays one.

mod aio_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimDevice, SimFs, SimRng, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

use aio_util::named::{
    BytesRun, adaptive_and_static_write_identical_tables, db_get_err_releases_permit, diff_tables,
    forced_gap_writes_identical_tables,
};
use aio_util::{
    CountingFs, DIR, Model, TempDir, a_key, a_val, b_key, b_val, drain, load_a, load_a_manual,
    parse_b, pick, put_manual, seeds, sim_with, small_opts, within,
};

const N_A: usize = 3_000;
const N_B: usize = 400;
const READERS: usize = 8;
const READER_OPS: usize = 500;
const WRITER_OPS: u64 = 2_000;

/// How a run sets up its store.
#[derive(Debug, Clone, Copy)]
enum Mode {
    Adaptive,
    StaticOption,
    Forced11,
    Gap(u8),
}

fn opts_for(mode: Mode) -> Options {
    let mut o = small_opts(Background::Threads);
    o.adaptive_io = !matches!(mode, Mode::StaticOption);
    o
}

fn apply(db: &Db, mode: Mode) {
    match mode {
        Mode::Forced11 => db.force_io_limits(Some((1, 1))),
        Mode::Gap(g) => db.force_io_gap(Some(g)),
        Mode::Adaptive | Mode::StaticOption => {}
    }
}

/// Stops a `Background::Threads` store's gated background work before its stats are read for
/// quiescence: the user threads have joined, but the flush and compaction workers may still hold a
/// gated op. With no write running:
///
/// - `flush` returns once every sealed memtable is flushed; what the flush
///   worker does after that (WAL deletions, a directory sync) is not gated
///   (`GatedFs` gates table reads and writes only), and no memtable is
///   left to flush;
/// - `compact` waits for a running compaction (its claim is released only
///   after its last table I/O), then runs every triggered compaction on
///   this thread until none is due, so none is left for the worker.
///
/// No sleep and no retry: both calls are synchronous.
fn stop_background(db: &Db, ctx: &str) {
    db.flush()
        .unwrap_or_else(|e| panic!("{ctx}: drain: flush: {e}"));
    db.compact()
        .unwrap_or_else(|e| panic!("{ctx}: drain: compact: {e}"));
}

/// Checks `v`, what a get of B key `i` returned: every byte is that of a version of this key, and
/// the writer has begun that version. `begun` is the newest version whose write had begun, loaded
/// after the get. The writer publishes a version before it writes it: a get may return a value
/// before the writer's `put` returns.
fn check_b(i: usize, v: &[u8], begun: u64) -> Result<(), String> {
    let head = String::from_utf8_lossy(&v[..v.len().min(24)]);
    let what = match parse_b(v) {
        None => "wrong bytes: not a whole value of any version".to_string(),
        Some((j, _)) if j != i => format!("wrong key: the value is one of B {j}"),
        Some((_, ver)) if ver > begun => {
            format!("version too new: {ver}, and the writer has begun only {begun}")
        }
        Some(_) => return Ok(()),
    };
    Err(format!(
        "B {i} read a value that was never written: {what}: {head:?}, {} bytes",
        v.len()
    ))
}

/// [`check_b`] refuses each kind of value that was never written, and says which it is.
#[test]
fn check_b_names_what_is_wrong() {
    let v = b_val(231, 659);
    for begun in [659, 660] {
        assert_eq!(check_b(231, &v, begun), Ok(()), "begun {begun}");
    }
    let refused = |i, v: &[u8], begun, why: &str| {
        let e = check_b(i, v, begun).expect_err(why);
        assert!(e.contains(why), "{e}");
    };
    refused(231, &v, 658, "version too new");
    refused(230, &v, 659, "wrong key");
    // Any byte, also far behind the ones the message shows, and any length.
    for at in 0..v.len() {
        let mut bad = v.clone();
        bad[at] ^= 1;
        assert!(check_b(231, &bad, 659).is_err(), "byte {at}");
    }
    let mut last = v.clone();
    *last.last_mut().unwrap() ^= 1;
    refused(231, &last, 659, "wrong bytes");
    refused(231, &v[..v.len() - 1], 659, "wrong bytes");
    refused(231, &[&v[..], b"9"].concat(), 659, "wrong bytes");
    refused(231, b"", 659, "wrong bytes");
}

/// The concurrent run of the "results unchanged" tests on `fs` at `dir`.
fn concurrent_results(fs: Arc<dyn Fs>, dir: &Path, mode: Mode, ctx: &str) {
    let db = Db::open(fs, dir, opts_for(mode)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    apply(&db, mode);
    let a = Arc::new(load_a(&db, N_A));
    db.compact().unwrap();
    let db = Arc::new(db);
    let begun = Arc::new(AtomicU64::new(0));
    let ctx = ctx.to_string();

    let writer = {
        let (db, begun) = (Arc::clone(&db), Arc::clone(&begun));
        thread::spawn(move || {
            let mut rng = SimRng::new(0xB0B);
            let mut m: BTreeMap<usize, Option<u64>> = BTreeMap::new();
            for ver in 1..=WRITER_OPS {
                // Before the write: a reader may see it before `put` returns.
                begun.store(ver, Ordering::SeqCst);
                let i = rng.below(N_B as u64) as usize;
                if rng.chance(1, 8) {
                    db.delete(&b_key(i)).unwrap();
                    m.insert(i, None);
                } else {
                    db.put(&b_key(i), &b_val(i, ver)).unwrap();
                    m.insert(i, Some(ver));
                }
            }
            m
        })
    };
    let readers: Vec<_> = (0..READERS)
        .map(|t| {
            let (db, a, begun, ctx) = (
                Arc::clone(&db),
                Arc::clone(&a),
                Arc::clone(&begun),
                ctx.clone(),
            );
            thread::spawn(move || {
                let mut rng = SimRng::new(0x5EED ^ t as u64);
                for _ in 0..READER_OPS {
                    match rng.below(10) {
                        0..=5 => {
                            let i = pick(&mut rng, N_A);
                            assert_eq!(
                                db.get(&a_key(i)).unwrap(),
                                Some(a_val(i)),
                                "{ctx}: get A {i}"
                            );
                        }
                        6 | 7 => {
                            let idx: Vec<usize> = (0..6).map(|_| pick(&mut rng, N_A)).collect();
                            let mut keys: Vec<Vec<u8>> = idx.iter().map(|&i| a_key(i)).collect();
                            keys.push(a_key(N_A + 5));
                            let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
                            let got = db.multi_get(&refs).unwrap();
                            for (j, &i) in idx.iter().enumerate() {
                                assert_eq!(got[j], Some(a_val(i)), "{ctx}: multi_get A {i}");
                            }
                            assert_eq!(got[6], None, "{ctx}: multi_get of an absent key");
                        }
                        8 => {
                            let i = pick(&mut rng, N_A - 20);
                            let got = db.scan(&a_key(i), Some(&a_key(i + 16)), 100).unwrap();
                            let want: Vec<(Vec<u8>, Vec<u8>)> = a
                                .range(a_key(i)..a_key(i + 16))
                                .map(|(k, v)| (k.clone(), v.clone()))
                                .collect();
                            assert!(got == want, "{ctx}: scan from A {i}");
                        }
                        _ => {
                            let i = rng.below(N_B as u64) as usize;
                            if let Some(v) = db.get(&b_key(i)).unwrap() {
                                // After the get, so it covers what the get saw.
                                let begun = begun.load(Ordering::SeqCst);
                                check_b(i, &v, begun).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                            }
                        }
                    }
                }
            })
        })
        .collect();
    let (db, m) = within(&format!("{ctx}: the concurrent run"), move || {
        for r in readers {
            r.join().unwrap();
        }
        let m = writer.join().unwrap();
        (db, m)
    });
    // The end state, whole.
    let mut want: Model = (*a).clone();
    for (i, v) in &m {
        if let Some(ver) = v {
            want.insert(b_key(*i), b_val(*i, *ver));
        }
    }
    let all = db.scan(b"", None, usize::MAX).unwrap();
    let got: Model = all.into_iter().collect();
    assert!(
        got == want,
        "{ctx}: the end state differs from the model ({} keys against {})",
        got.len(),
        want.len()
    );
    for (i, v) in &m {
        let want_v = v.map(|ver| b_val(*i, ver));
        assert_eq!(
            db.get(&b_key(*i)).unwrap(),
            want_v,
            "{ctx}: final get B {i}"
        );
    }
    let (db2, ctx2) = (Arc::clone(&db), ctx.clone());
    within(&format!("{ctx}: drain"), move || {
        stop_background(&db2, &ctx2)
    });
    let s = db.io_stats();
    assert_eq!(
        (s.fg.in_flight, s.bg.in_flight, s.fg.waiting, s.bg.waiting),
        (0, 0, 0, 0),
        "{ctx}: not quiescent after the run: {s:?}"
    );
    assert!(s.fg.ops > 0, "{ctx}: no gated foreground op: {s:?}");
    let db = Arc::try_unwrap(db).expect("the only handle");
    within(&format!("{ctx}: close"), move || db.close().unwrap());
}

fn sim_run(fs: SimFs, mode: Mode, ctx: &str) {
    concurrent_results(Arc::new(fs), Path::new(DIR), mode, ctx);
}

fn std_run(mode: Mode, ctx: &str) {
    let dir = TempDir::new("engine");
    concurrent_results(StdFs::uncached(), &dir.0.join("db"), mode, ctx);
}

#[test]
fn results_unchanged_sim_adaptive() {
    sim_run(
        sim_with(SimDevice::mac()),
        Mode::Adaptive,
        "SimFs + device, adaptive",
    );
}

#[test]
fn results_unchanged_sim_static_option() {
    sim_run(
        sim_with(SimDevice::mac()),
        Mode::StaticOption,
        "SimFs + device, adaptive_io = false",
    );
}

#[test]
fn results_unchanged_sim_forced_limits_1_1() {
    sim_run(
        sim_with(SimDevice::mac()),
        Mode::Forced11,
        "SimFs + device, T = B = 1",
    );
}

#[test]
fn results_unchanged_sim_forced_gaps() {
    sim_run(
        sim_with(SimDevice::mac()),
        Mode::Gap(0),
        "SimFs + device, g = 0",
    );
    sim_run(
        sim_with(SimDevice::mac()),
        Mode::Gap(63),
        "SimFs + device, g = 63",
    );
}

#[test]
fn results_unchanged_sim_without_a_clock() {
    sim_run(SimFs::new(), Mode::Adaptive, "SimFs, no device (static)");
}

#[test]
fn results_unchanged_std_adaptive() {
    std_run(Mode::Adaptive, "StdFs::uncached, adaptive");
}

#[test]
fn results_unchanged_std_static_option() {
    std_run(Mode::StaticOption, "StdFs::uncached, adaptive_io = false");
}

#[test]
fn results_unchanged_std_forced_limits_1_1() {
    std_run(Mode::Forced11, "StdFs::uncached, T = B = 1");
}

// ---------------------------------------------------------------------------
// No deadlock

/// At `T` = `B` = 1, with `l0_stop_trigger` 2 and `max_imms` 1, 2 writers
/// stall on the flush and compaction workers while 2 readers read; the run
/// completes, and the stall promoted background ops.
fn stalls_complete(fs: Arc<dyn Fs>, dir: &Path, ctx: &str) {
    let mut o = small_opts(Background::Threads);
    o.memtable_bytes = 32 << 10;
    o.l0_stop_trigger = 2;
    o.max_imms = 1;
    let db = Arc::new(Db::open(fs, dir, o).unwrap());
    db.force_io_limits(Some((1, 1)));
    let a = load_a(&db, 600);
    let a = Arc::new(a);
    let ctx2 = ctx.to_string();
    let db2 = Arc::clone(&db);
    within(&format!("{ctx}: stalled writers at T = B = 1"), move || {
        let mut hs = Vec::new();
        for w in 0..2u64 {
            let db = Arc::clone(&db2);
            hs.push(thread::spawn(move || {
                for n in 0..1_500u64 {
                    let i = ((w * 7919 + n * 31) % N_B as u64) as usize;
                    db.put(&b_key(i), &b_val(i, w * 1_000_000 + n + 1)).unwrap();
                }
            }));
        }
        for r in 0..2u64 {
            let (db, a, ctx) = (Arc::clone(&db2), Arc::clone(&a), ctx2.clone());
            hs.push(thread::spawn(move || {
                let mut rng = SimRng::new(r);
                for _ in 0..500 {
                    let i = pick(&mut rng, 600);
                    assert_eq!(
                        db.get(&a_key(i)).unwrap().as_ref(),
                        a.get(&a_key(i)),
                        "{ctx}: get A {i}"
                    );
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
    });
    let (db2, ctx2) = (Arc::clone(&db), ctx.to_string());
    within(&format!("{ctx}: drain"), move || {
        stop_background(&db2, &ctx2)
    });
    let s = db.io_stats();
    assert!(
        s.promotions > 0,
        "{ctx}: premise: writers stalled on background work, which must have run at \
         foreground rank: {s:?}"
    );
    assert_eq!(
        (s.fg.in_flight, s.bg.in_flight, s.fg.waiting, s.bg.waiting),
        (0, 0, 0, 0),
        "{ctx}: not quiescent: {s:?}"
    );
    let db = Arc::try_unwrap(db).expect("the only handle");
    within(&format!("{ctx}: close"), move || db.close().unwrap());
}

#[test]
fn stalled_writers_at_t_1_b_1_complete_sim() {
    stalls_complete(
        Arc::new(sim_with(SimDevice::mac())),
        Path::new(DIR),
        "SimFs + device",
    );
}

#[test]
fn stalled_writers_at_t_1_b_1_complete_std() {
    let dir = TempDir::new("stall");
    stalls_complete(StdFs::uncached(), &dir.0.join("db"), "StdFs::uncached");
}

/// `close` and `drop` return while the workers are busy at `T` = `B` = 1.
#[test]
fn close_and_drop_with_busy_workers_return() {
    for close in [true, false] {
        let ctx = if close { "close" } else { "drop" };
        let fs = sim_with(SimDevice::mac());
        let db = Db::open(
            Arc::new(fs),
            Path::new(DIR),
            small_opts(Background::Threads),
        )
        .unwrap();
        db.force_io_limits(Some((1, 1)));
        for i in 0..3_000usize {
            db.put(&b_key(i % N_B), &b_val(i % N_B, i as u64 + 1))
                .unwrap();
        }
        within(ctx, move || {
            if close {
                db.close().unwrap();
            } else {
                drop(db);
            }
        });
    }
}

#[test]
fn a_failed_get_releases_its_permit() {
    db_get_err_releases_permit();
}

// ---------------------------------------------------------------------------
// Table bytes

#[test]
fn adaptive_and_static_mode_write_identical_tables() {
    adaptive_and_static_write_identical_tables();
}

#[test]
fn a_forced_live_gap_writes_identical_tables() {
    forced_gap_writes_identical_tables();
}

/// The premise that makes the adaptive-against-static comparison bite:
/// on the Mac device the fitted `g` is about 32 (a/b = 9.3 / 0.29 at depth
/// 1), and the workload's reads (key pages with their whole groups of 1
/// or 2 run pages, so 2- and 3-page reads) give the fit two buckets; so the live `g` has left the
/// prior 1 by the time the overwrites and `compact_all` write tables. If
/// this fails while the comparison passes, the comparison proved little.
#[test]
fn the_adaptive_bytes_run_moves_the_live_gap() {
    let run = BytesRun {
        device: Some(SimDevice::mac()),
        adaptive: true,
        read_gap_pages: 1,
        forced_gap: None,
    };
    let (_, gap) = run.run(true);
    assert!(
        gap.is_some_and(|g| g != 1),
        "the adaptive bytes run ended at live g {gap:?}, the prior"
    );
}

/// The option's `g` sets `R`, and the fixture sees it (a run at `read_gap_pages` 32 writes other
/// tables than at 1). Without this the two tests above could pass on a workload `R` never touches.
#[test]
fn the_bytes_fixture_sees_r() {
    let base = BytesRun {
        device: None,
        adaptive: false,
        read_gap_pages: 1,
        forced_gap: None,
    };
    let wide = BytesRun {
        read_gap_pages: 32,
        ..base
    };
    let (a, _) = base.run(false);
    let (b, _) = wide.run(false);
    assert!(!a.is_empty(), "fixture: no table");
    assert!(
        a != b,
        "read_gap_pages 1 and 32 wrote identical tables ({}): the workload does not \
         exercise R",
        diff_tables(&a, &b)
    );
}

// ---------------------------------------------------------------------------
// Determinism

/// One seeded run: the trace and the table reads.
fn traced_run(seed: u64) -> (String, Vec<aio_util::Read>) {
    let mut dev = SimDevice::mac();
    dev.jitter_pct = 10;
    dev.seed = seed;
    let fs = sim_with(dev);
    let cfs = CountingFs::logging(Arc::new(fs));
    let db = Db::open(cfs.arc(), Path::new(DIR), small_opts(Background::Manual)).unwrap();
    let n = 2_000;
    for i in 0..n {
        put_manual(&db, &a_key(i), &a_val(i));
    }
    let mut rng = SimRng::new(seed);
    for _ in 0..3_000 {
        let i = pick(&mut rng, n);
        assert_eq!(db.get(&a_key(i)).unwrap(), Some(a_val(i)));
    }
    for _ in 0..50 {
        let i = pick(&mut rng, n);
        db.scan(&a_key(i), None, 30).unwrap();
    }
    for i in (0..n).step_by(4) {
        put_manual(&db, &a_key(i), &a_val(i + 1));
    }
    let trace = db.io_trace();
    assert!(
        trace.len() >= 2,
        "seed {seed}: fixture: only {} rounds",
        trace.len()
    );
    db.close().unwrap();
    (format!("{trace:?}"), cfs.counts.take_log())
}

#[test]
fn the_same_seed_gives_the_same_trace_and_reads() {
    for seed in seeds(2) {
        let (t1, r1) = traced_run(seed);
        let (t2, r2) = traced_run(seed);
        let ctx = format!("seed {seed} (replay with GLUON_AIO_SEED={seed})");
        assert!(t1 == t2, "{ctx}: two traces differ:\n{t1}\n{t2}");
        assert_eq!(r1.len(), r2.len(), "{ctx}: read counts differ");
        if let Some(i) = r1.iter().zip(&r2).position(|(x, y)| x != y) {
            panic!("{ctx}: read {i} differs: {:?} against {:?}", r1[i], r2[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Stats and classes

/// Per phase on a `Manual` store over a `CountingFs`: synced puts touch no
/// table and count as ungated; `run_background_once` counts as background
/// only; gets count as foreground only, read bytes included; and the
/// classes sum to the gated ops below the store.
#[test]
fn stats_match_the_ops_below_the_store_per_class() {
    let fs = sim_with(SimDevice::mac());
    let cfs = CountingFs::new(Arc::new(fs));
    let db = Db::open(cfs.arc(), Path::new(DIR), small_opts(Background::Manual)).unwrap();
    let c = &cfs.counts;

    // Synced puts: about 160 KB, so at most two memtables seal and none
    // waits for a flush (`Manual` runs none until asked).
    let (s0, st0) = (c.snap(), db.io_stats());
    let puts = 200u64;
    for i in 0..puts as usize {
        let mut b = WriteBatch::new();
        b.put(&a_key(i), &a_val(i));
        db.write(&b, true).unwrap();
    }
    let (s1, st1) = (c.snap(), db.io_stats());
    let d = s1.minus(&s0);
    assert_eq!(
        d.table_reads + d.table_writes,
        0,
        "fixture: puts touched a table: {d:?}"
    );
    assert_eq!(
        (st1.fg.ops, st1.bg.ops),
        (st0.fg.ops, st0.bg.ops),
        "puts were gated: {st1:?}"
    );
    let ungated = st1.ungated.ops - st0.ungated.ops;
    assert!(
        ungated >= puts && ungated <= d.other_data_ops,
        "ungated ops of {puts} synced puts: {ungated}, outside [{puts}, {}] ({d:?})",
        d.other_data_ops
    );
    assert!(d.other_syncs >= puts, "fixture: {d:?}");

    // Background steps: the sealed memtables' flushes, then a flush of
    // the rest and its steps (all on this thread, `Manual`).
    drain(&db);
    let (s2, st2) = (c.snap(), db.io_stats());
    let d = s2.minus(&s1);
    assert!(d.gated() > 0, "fixture: no flush ran: {d:?}");
    assert_eq!(
        st2.fg.ops, st1.fg.ops,
        "run_background_once counted as foreground: {st2:?}"
    );
    assert_eq!(
        st2.bg.ops - st1.bg.ops,
        d.gated(),
        "background ops against the gated ops below: {d:?}, {st2:?}"
    );

    // Gets.
    let mut rng = SimRng::new(7);
    let rb0 = c.table_read_bytes.load(Ordering::SeqCst);
    for _ in 0..2_000 {
        let i = pick(&mut rng, puts as usize);
        assert_eq!(db.get(&a_key(i)).unwrap(), Some(a_val(i)));
    }
    let (s3, st3) = (c.snap(), db.io_stats());
    let d = s3.minus(&s2);
    let rb = c.table_read_bytes.load(Ordering::SeqCst) - rb0;
    assert!(d.table_reads > 0, "fixture: gets read no table");
    assert_eq!(
        (st3.fg.ops - st2.fg.ops, st3.bg.ops - st2.bg.ops),
        (d.gated(), 0),
        "gets: {d:?}, {st3:?}"
    );
    assert_eq!(st3.fg.bytes - st2.fg.bytes, rb, "foreground read bytes");
    assert_eq!(
        d.other_data_ops, 0,
        "fixture: gets touched the WAL or manifest"
    );
    assert_eq!(
        st3.ungated.ops, st2.ungated.ops,
        "gets counted as ungated: {st3:?}"
    );

    // In all.
    assert_eq!(
        st3.fg.ops + st3.bg.ops,
        c.snap().gated(),
        "the classes against every gated op below the store: {st3:?}"
    );
    assert_eq!(
        st3.promotions, 0,
        "run_background_once is no inline step: {st3:?}"
    );
    assert_eq!(st3.gap_prior, 1, "{st3:?}");
    db.close().unwrap();
}

/// `Background::Inline`: a write that fills the memtable flushes on the
/// writer's thread, which waits on it: its ops are background, promoted.
#[test]
fn inline_flushes_are_promoted() {
    let fs = sim_with(SimDevice::mac());
    let db = Db::open(Arc::new(fs), Path::new(DIR), small_opts(Background::Inline)).unwrap();
    for i in 0..2_000 {
        db.put(&a_key(i), &a_val(i)).unwrap();
    }
    let s = db.io_stats();
    assert!(
        s.bg.ops > 0,
        "inline flushes counted no background op: {s:?}"
    );
    assert!(
        s.promotions > 0 && s.promotions <= s.bg.ops,
        "inline flushes: {} promotions of {} background ops: {s:?}",
        s.promotions,
        s.bg.ops
    );
    db.close().unwrap();
}

/// `Options::adaptive_io` defaults to true; with false the stats say
/// Static and keep the option's gap.
#[test]
fn the_option_and_static_stats() {
    assert!(
        Options::default().adaptive_io,
        "adaptive_io defaults to true"
    );
    let mut o = small_opts(Background::Manual);
    o.adaptive_io = false;
    o.read_gap_pages = 4;
    let db = Db::open(Arc::new(sim_with(SimDevice::mac())), Path::new(DIR), o).unwrap();
    load_a_manual(&db, 500);
    for i in 0..500 {
        db.get(&a_key(i)).unwrap();
    }
    let s = db.io_stats();
    assert_eq!(s.mode, gluon_storage::fs::gate::IoMode::Static, "{s:?}");
    assert_eq!((s.gap, s.gap_prior), (4, 4), "{s:?}");
    assert_eq!(s.compaction_read_pages, 64, "{s:?}");
    assert_eq!(s.fg.waits + s.bg.waits, 0, "static mode waited: {s:?}");
    db.close().unwrap();
}

/// A store's stats on a file system with a clock are adaptive from the
/// open: Startup or later, never Static.
#[test]
fn a_store_with_a_clock_is_adaptive() {
    let db = Db::open(
        Arc::new(sim_with(SimDevice::mac())),
        Path::new(DIR),
        small_opts(Background::Manual),
    )
    .unwrap();
    let s = db.io_stats();
    assert_ne!(s.mode, gluon_storage::fs::gate::IoMode::Static, "{s:?}");
    db.close().unwrap();
    let db = Db::open(
        Arc::new(SimFs::new()),
        Path::new(DIR),
        small_opts(Background::Manual),
    )
    .unwrap();
    let s = db.io_stats();
    assert_eq!(
        s.mode,
        gluon_storage::fs::gate::IoMode::Static,
        "no clock, static: {s:?}"
    );
    db.close().unwrap();
}
