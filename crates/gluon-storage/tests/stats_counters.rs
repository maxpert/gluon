//! The counters of [`Db::stats`] and [`Db::background_error`].
//!
//! Small deterministic workloads with exact values: each counter moves for
//! its own cause, and the parts that must not move are compared whole. Time
//! comes from a clock that only the test moves ([`ClockFs`]). A stalled
//! writer is held by work the test has not run yet (`Manual`) or by a gate,
//! never by a sleep.
//!
//! Run: `cargo test -p gluon-storage --release --test stats_counters`.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, base, is_log, is_table, log_files, open, wait_until};
use gluon_storage::db::{
    Background, BackgroundStats, DbStats, IterOptions, RetentionStats, StallCount, StallStats,
    WorkStats,
};
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, SimOp, WritableFile};
use gluon_storage::{Db, Error, Options, WriteBatch};

/// A hang guard: no passing test waits this long.
const HANG: Duration = Duration::from_secs(60);

/// The header of a log segment (FORMAT.md).
const LOG_HEADER: u64 = 64;

// ───────────────────────────── the clock ─────────────────────────────

/// A clock that moves only when a test adds to it.
#[derive(Debug, Default)]
struct TestClock(AtomicU64);

impl TestClock {
    fn tick(&self, ns: u64) {
        self.0.fetch_add(ns, Ordering::SeqCst);
    }
}

impl IoClock for TestClock {
    fn now_ns(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

/// `inner` with a [`TestClock`].
#[derive(Debug)]
struct ClockFs {
    inner: Arc<HookFs>,
    clock: Arc<TestClock>,
}

impl Fs for ClockFs {
    fn create_dir_all(&self, p: &Path) -> io::Result<()> {
        self.inner.create_dir_all(p)
    }
    fn create(&self, p: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(p)
    }
    fn open(&self, p: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(p)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, p: &Path) -> io::Result<()> {
        self.inner.remove(p)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, p: &Path) -> bool {
        self.inner.exists(p)
    }
    fn sync_file(&self, p: &Path) -> io::Result<()> {
        self.inner.sync_file(p)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, p: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(p)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        Some(Arc::clone(&self.clock) as Arc<dyn IoClock>)
    }
    fn simulated(&self) -> bool {
        true
    }
}

struct Rig {
    hook: Arc<HookFs>,
    clock: Arc<TestClock>,
    fs: Arc<dyn Fs>,
}

fn rig() -> Rig {
    let hook = HookFs::over(&SimFs::new());
    let clock = Arc::new(TestClock::default());
    let fs = Arc::new(ClockFs {
        inner: Arc::clone(&hook),
        clock: Arc::clone(&clock),
    });
    Rig { hook, clock, fs }
}

/// Creating a table takes `ns`; nothing else takes time.
fn tables_take(r: &Rig, ns: u64) {
    let clock = Arc::clone(&r.clock);
    r.hook.set_hook(move |ev| {
        if matches!(ev, Ev::Create(p) if is_table(p)) {
            clock.tick(ns);
        }
        Ok(())
    });
}

// ───────────────────────────── helpers ─────────────────────────────

fn opts(mode: Background) -> Options {
    let mut o = base(mode);
    o.reserve_bytes = Some(0);
    o.adaptive_io = false;
    o
}

/// Options whose memtable one [`big`] put fills.
fn tiny(mode: Background) -> Options {
    let mut o = opts(mode);
    o.memtable_bytes = 4 << 10;
    o
}

/// Puts `key` with a value larger than [`tiny`]'s memtable.
fn big(db: &Db, key: &str) {
    db.put(key.as_bytes(), &[7; 5_000]).expect("put");
}

fn step(db: &Db) {
    assert!(db.run_background_once().expect("a step"), "no step was due");
}

/// `(count, time_ns, waiting)`.
fn stall(s: StallCount) -> (u64, u64, u64) {
    (s.count, s.time_ns, s.waiting)
}

/// `(count, bytes_read, bytes_written, time_ns)`.
fn work(w: WorkStats) -> (u64, u64, u64, u64) {
    (w.count, w.bytes_read, w.bytes_written, w.time_ns)
}

/// Runs `write` on a thread, which must stop for the cause `of` picks;
/// checks one waiting writer, one count and a time that runs with the
/// clock; then `free`s it and checks the end.
fn stalls_once(
    r: &Rig,
    db: &Db,
    of: impl Fn(&StallStats) -> StallCount,
    write: impl FnOnce() + Send,
    free: impl FnOnce(),
) {
    assert_eq!(db.stats().stalls, StallStats::default(), "no stall yet");
    thread::scope(|s| {
        let h = s.spawn(write);
        let waits = wait_until(HANG, || of(&db.stats().stalls).waiting == 1);
        r.clock.tick(500);
        let held = db.stats().stalls;
        free();
        h.join().expect("the writer");
        assert!(waits, "the writer never showed as waiting");
        assert_eq!(stall(of(&held)), (1, 500, 1), "while it waits");
        assert_eq!(stall(held.total()), (1, 500, 1), "no other cause");
    });
    r.clock.tick(500);
    let done = db.stats().stalls;
    assert_eq!(stall(of(&done)), (1, 500, 0), "after it");
    assert_eq!(stall(done.total()), (1, 500, 0), "no other cause after it");
}

// ───────────────────────────── operations ─────────────────────────────

#[test]
fn writes_count_by_kind_and_only_once_applied() {
    let sim = SimFs::new();
    let db = open(Arc::new(sim.clone()), opts(Background::Manual)).expect("open");
    db.put(b"a", b"1234").expect("put"); // 5 B
    db.delete(b"a").expect("delete"); // 1 B
    db.delete_range(b"b", Some(b"cd")).expect("delete_range"); // 3 B
    let mut b = WriteBatch::new();
    b.put(b"k1", b"v").put(b"k2", b"").delete(b"k3"); // 3 + 2 + 2 B
    db.write(&b, true).expect("write");
    // Refused: counts nothing.
    db.write(&WriteBatch::new(), false).expect_err("empty");
    db.put(&[1; 2_000], b"").expect_err("a key too long");

    let s = db.stats();
    let o = s.ops;
    assert_eq!((o.puts, o.deletes, o.range_deletes), (3, 2, 1));
    assert_eq!((o.batches, o.user_bytes_written), (4, 16));
    let logs = log_files(&sim);
    let log: u64 = logs
        .iter()
        .map(|p| sim.read_all(p).expect("log").len() as u64 - LOG_HEADER)
        .sum();
    assert_eq!(s.background.log_bytes, log, "log bytes");

    // Nothing else moved.
    assert_eq!((o.gets, o.gets_found, o.iterators), (None, None, None));
    assert_eq!(s.stalls, StallStats::default());
    assert_eq!(s.background.flushes, WorkStats::default());
    assert!(s.background.compactions.is_empty());
    assert_eq!(s.retention, RetentionStats::default());
    assert_eq!(s.compaction_backlog_bytes, 0);
}

#[test]
fn reads_count_only_when_asked() {
    // Through the pages, and through the entry cache (its hits too).
    for share in [0, 50] {
        for on in [false, true] {
            let mut o = opts(Background::Manual);
            o.block_cache_bytes = 16 << 20;
            o.entry_cache_share = share;
            o.count_reads = on;
            let db = open(Arc::new(SimFs::new()), o).expect("open");
            let counts = |db: &Db| {
                let o = db.stats().ops;
                (o.gets, o.gets_found, o.iterators)
            };
            let want = |g, f, i| {
                if on {
                    (Some(g), Some(f), Some(i))
                } else {
                    (None, None, None)
                }
            };
            db.put(b"a", b"1").expect("put");
            db.put(b"gone", b"1").expect("put");
            db.delete(b"gone").expect("delete");
            assert_eq!(counts(&db), want(0, 0, 0));

            for _ in 0..2 {
                assert!(db.get(b"a").expect("get").is_some());
            }
            assert!(db.get(b"gone").expect("get").is_none());
            assert_eq!(counts(&db), want(3, 2, 0), "get, share {share}");

            let snap = db.snapshot();
            for _ in 0..2 {
                assert!(db.get_at(&snap, b"a").expect("get_at").is_some());
            }
            assert!(db.get_at(&snap, b"none").expect("get_at").is_none());
            assert_eq!(counts(&db), want(6, 4, 0), "get_at, share {share}");

            db.multi_get(&[b"a", b"none", b"a"]).expect("multi_get");
            assert_eq!(counts(&db), want(9, 6, 0), "multi_get");

            let mut it = db.iter(IterOptions::default()).expect("iter");
            it.seek_to_first().expect("seek");
            it.next().expect("next");
            drop(it);
            db.scan(b"", None, 10).expect("scan");
            db.scan_at(&snap, b"", None, 10).expect("scan_at");
            let bad = IterOptions::default().lower_bound(b"b").upper_bound(b"a");
            assert!(db.iter(bad).is_err());
            assert_eq!(counts(&db), want(9, 6, 3), "iterators");
            assert_eq!(db.stats().ops.batches, 3, "reads are not writes");
        }
    }
}

// ───────────────────────────── background work ─────────────────────────────

#[test]
fn flushes_and_compactions_count_once_with_their_bytes_and_time() {
    let r = rig();
    let db = open(Arc::clone(&r.fs), opts(Background::Manual)).expect("open");
    tables_take(&r, 1_000);
    let mut l0 = 0;
    for round in 1..=2u64 {
        for i in 0..50u32 {
            db.put(&i.to_be_bytes(), &[round as u8; 100]).expect("put");
        }
        db.flush().expect("flush");
        l0 = db.shape().bytes[0];
        let b = db.stats().background;
        assert_eq!(work(b.flushes), (round, 0, l0, round * 1_000));
        assert!(b.compactions.is_empty(), "no compaction yet");
    }

    db.compact().expect("compact");
    let shape = db.shape();
    assert_eq!(shape.tables, [0, 1], "fixture: one L1 table");
    let l1 = shape.bytes[1];
    let s = db.stats();
    let b = &s.background;
    assert_eq!(
        work(b.flushes),
        (2, 0, l0, 2_000),
        "a compaction is no flush"
    );
    assert_eq!(b.compactions.len(), 2);
    assert_eq!(b.compactions[0], WorkStats::default());
    assert_eq!(work(b.compactions[1]), (1, l0, l1, 1_000));
    assert_eq!(b.compactions_total(), b.compactions[1]);

    // Amplification, by its definition.
    let user = s.ops.user_bytes_written;
    assert_eq!(user, 2 * 50 * 104);
    let want = (b.log_bytes + l0 + l1) as f64 / user as f64;
    assert_eq!(s.write_amplification(), Some(want));

    // The shape, and nothing else.
    let shown: Vec<_> = s.levels.iter().map(|l| (l.tables, l.bytes)).collect();
    assert_eq!(shown, [(0, 0), (1, l1)]);
    assert_eq!(s.stalls, StallStats::default());
    assert_eq!(s.retention, RetentionStats::default());

    // A flush and a compaction with nothing to do count nothing.
    db.flush().expect("flush");
    db.compact().expect("compact");
    assert_eq!(db.stats(), s);

    // After a reopen everything is 0 but the shape.
    db.close().expect("close");
    let db = open(Arc::clone(&r.fs), opts(Background::Manual)).expect("reopen");
    let again = db.stats();
    let mut want = DbStats::default();
    want.levels = s.levels.clone();
    assert_eq!(again, want);
    assert_eq!(again.write_amplification(), None);
}

/// A compaction that stops at a damaged input counts nothing, however often
/// it is asked for; what ran before it counts once.
#[test]
fn a_compaction_refused_for_damage_is_not_counted() {
    use verify_util::{PAGE, frame_near, fresh, in_page, open_rw, rot_in, sim_tables, table_where};
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    rot_in(&fs, &t.path, in_page(frame_near(&t, 0.4), 0, PAGE));
    let db = open_rw(&fs);
    db.compact_all().expect_err("a damaged input");
    let first = db.stats().background;
    let level = first.compactions.get(t.level + 1).copied();
    assert_eq!(level.unwrap_or_default(), WorkStats::default());
    db.compact_all().expect_err("still damaged");
    assert_eq!(db.stats().background, first, "a refusal counted as work");
    assert_eq!(first.newer_tables, 0, "damaged is not newer");
    assert_eq!(db.bad_tables().len(), 1);
    assert!(db.background_error().is_none(), "it poisons nothing");
}

#[test]
fn the_backlog_is_what_the_triggers_ask_for() {
    let mut o = tiny(Background::Manual);
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 1;
    let db = open(Arc::new(SimFs::new()), o).expect("open");
    big(&db, "a");
    big(&db, "b"); // Seals "a".
    step(&db);
    assert_eq!(db.shape().tables, [1]);
    assert_eq!(db.stats().compaction_backlog_bytes, 0, "below the trigger");
    big(&db, "c"); // Seals "b".
    step(&db);
    assert_eq!(db.shape().tables, [2]);
    assert_eq!(db.stats().compaction_backlog_bytes, db.shape().bytes[0]);
    step(&db);
    let s = db.shape();
    assert_eq!((s.tables[0], s.tables.len()), (0, 2));
    assert_eq!(db.stats().compaction_backlog_bytes, s.bytes[1] - 1);
}

/// The levels count their tables, the bytes of their files and those not loaded, and
/// asking loads none.
#[test]
fn the_levels_count_their_tables() {
    let r = rig();
    let mut o = opts(Background::Manual);
    o.metadata_limit = Some(1);
    let db = open(Arc::clone(&r.fs), o).expect("open");
    for round in 0..3 {
        for i in 0..200 {
            let key = format!("{round}{i:03}");
            db.put(key.as_bytes(), &[round; 700]).expect("put");
        }
        db.flush().expect("flush");
        if round == 0 {
            db.compact_all().expect("compact_all");
        }
    }
    let shape = db.shape();
    assert!(shape.tables[0] == 2 && shape.tables.len() >= 2, "{shape:?}");
    let same = |loaded: bool| {
        let levels = db.stats().levels;
        assert_eq!(levels.len(), shape.tables.len());
        for (l, s) in levels.iter().enumerate() {
            assert_eq!(
                (s.tables, s.bytes),
                (shape.tables[l] as u64, shape.bytes[l])
            );
            // Those of L0 stay loaded until a compaction replaces them.
            let missing = if loaded || l == 0 { 0 } else { s.tables };
            assert_eq!(s.tables_not_loaded, missing, "L{l}");
        }
    };
    db.empty_table_cache();
    r.hook.set_hook(|ev| match ev {
        Ev::Open(p) if is_table(p) => Err(io::Error::other("stats opened a table")),
        _ => Ok(()),
    });
    same(false);
    r.hook.set_hook(|_| Ok(()));
}

// ───────────────────────────── stalls ─────────────────────────────

#[test]
fn a_stall_at_the_l0_stop_shows_while_it_lasts() {
    let r = rig();
    let mut o = tiny(Background::Manual);
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    let db = open(Arc::clone(&r.fs), o).expect("open");
    big(&db, "a");
    big(&db, "b"); // Seals "a".
    step(&db); // Flushes it: L0 is at its stop.
    let put = || {
        db.put(b"c", b"1").expect("put");
    };
    stalls_once(&r, &db, |s| s.l0_stop, put, || step(&db));
}

#[test]
fn a_stall_for_a_sealed_memtable_shows_while_it_lasts() {
    let r = rig();
    let mut o = tiny(Background::Manual);
    o.max_imms = 1;
    let db = open(Arc::clone(&r.fs), o).expect("open");
    big(&db, "a");
    big(&db, "b"); // Seals "a": the one slot is taken.
    let put = || big(&db, "c");
    stalls_once(&r, &db, |s| s.sealed_memtables, put, || step(&db));
}

#[test]
fn a_stall_for_memtable_bytes_shows_while_it_lasts() {
    let r = rig();
    let mut o = opts(Background::Threads);
    o.memtable_bytes = 64 << 10;
    o.max_imms = 4; // The share is 5 × 64 KiB.
    let db = open(Arc::clone(&r.fs), o).expect("open");
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let held = Arc::clone(&gate);
    r.hook.set_hook(move |ev| {
        if matches!(ev, Ev::Create(p) if is_table(p)) {
            held.pass();
        }
        Ok(())
    });
    let value = vec![7; 200 << 10];
    db.put(b"a", &value).expect("put");
    // Seals "a", whose flush the gate holds, and does not fit beside it.
    let put = || {
        db.put(b"b", &value).expect("put");
    };
    stalls_once(&r, &db, |s| s.memtable_bytes, put, || gate.open());
    db.close().expect("close");
}

#[test]
fn an_inline_flush_in_a_write_is_a_stall() {
    let r = rig();
    let db = open(Arc::clone(&r.fs), tiny(Background::Inline)).expect("open");
    tables_take(&r, 1_000);
    big(&db, "a");
    assert_eq!(db.stats().stalls, StallStats::default());
    big(&db, "b"); // Flushes "a" first.
    let s = db.stats();
    assert_eq!(stall(s.stalls.inline_work), (1, 1_000, 0));
    assert_eq!(stall(s.stalls.total()), (1, 1_000, 0));
    assert_eq!(s.background.flushes.count, 1);
    db.flush().expect("flush");
    let s = db.stats();
    assert_eq!(s.stalls.inline_work.count, 1, "a flush asked for is none");
    assert_eq!(s.background.flushes.count, 2);
}

// ───────────────────────────── what holds data back ─────────────────────────────

#[test]
fn snapshots_show_with_the_oldest_and_its_distance() {
    let db = open(Arc::new(SimFs::new()), opts(Background::Manual)).expect("open");
    let retained = |db: &Db| {
        let r = db.stats().retention;
        (r.snapshots, r.oldest_snapshot, r.oldest_snapshot_behind)
    };
    db.put(b"a", b"1").expect("put");
    let old = [db.snapshot(), db.snapshot()];
    assert_eq!(retained(&db), (2, Some(1), 0));
    db.put(b"b", b"1").expect("put");
    let new = db.snapshot();
    db.put(b"c", b"1").expect("put");
    assert_eq!(retained(&db), (3, Some(1), 2));
    drop(old);
    assert_eq!(retained(&db), (1, Some(2), 1));
    drop(new);
    assert_eq!(retained(&db), (0, None, 0));
}

#[test]
fn tables_an_iterator_keeps_show_until_it_ends() {
    let db = open(Arc::new(SimFs::new()), opts(Background::Manual)).expect("open");
    for _ in 0..2 {
        db.put(b"a", &[1; 500]).expect("put");
        db.flush().expect("flush");
    }
    let replaced = db.shape().bytes[0];
    let mut it = db.iter(IterOptions::default()).expect("iter");
    it.seek_to_first().expect("seek");
    assert_eq!(
        db.stats().retention.obsolete_table_bytes,
        0,
        "still current"
    );
    db.compact().expect("compact");
    assert_eq!(db.stats().retention.obsolete_table_bytes, replaced);
    drop(it);
    db.run_background_once().expect("the purge");
    assert_eq!(db.stats().retention, RetentionStats::default());
}

// ───────────────────────────── the background error ─────────────────────────────

fn is_no_space(e: &Error) -> bool {
    matches!(e, Error::NoSpace(io) if io.kind() == io::ErrorKind::StorageFull)
}

#[test]
fn a_failed_background_flush_keeps_its_cause() {
    let sim = SimFs::new();
    let db = open(Arc::new(sim.clone()), opts(Background::Threads)).expect("open");
    db.put(b"a", b"1").expect("put");
    assert!(db.background_error().is_none(), "a healthy store");
    sim.fail_next(SimOp::Create, is_table, io::ErrorKind::StorageFull, 1);
    db.flush().expect_err("the flush fails");
    let e = db.background_error().expect("a cause");
    assert!(is_no_space(&e), "{e:?}");

    // The next write says where to look.
    let e = db.put(b"b", b"1").expect_err("poisoned");
    assert!(matches!(e, Error::Poisoned), "{e:?}");
    assert!(e.to_string().contains("Db::background_error"), "{e}");
    assert_eq!(db.stats().ops.puts, 1, "a refused write");
    assert_eq!(db.stats().background, {
        let mut b = BackgroundStats::default();
        b.log_bytes = db.stats().background.log_bytes;
        b
    });

    // A later failure does not replace the first; `close` is as before.
    sim.fail_next(SimOp::Sync, is_log, io::ErrorKind::PermissionDenied, 1);
    db.sync_wal().expect_err("the second failure");
    assert_eq!(sim.faults_fired(), 2, "fixture: both faults fired");
    assert!(is_no_space(&db.background_error().expect("a cause")));
    assert!(is_no_space(&db.close().expect_err("close")));
}

#[test]
fn a_failed_write_and_a_panicked_flush_are_causes_too() {
    let sim = SimFs::new();
    let db = open(Arc::new(sim.clone()), opts(Background::Manual)).expect("open");
    sim.fail_next(SimOp::Append, is_log, io::ErrorKind::PermissionDenied, 1);
    db.put(b"a", b"1").expect_err("the append fails");
    match db.background_error() {
        Some(Error::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied),
        e => panic!("{e:?}"),
    }
    let s = db.stats();
    assert_eq!((s.ops.batches, s.background.log_bytes), (0, 0));

    let hook = HookFs::over(&SimFs::new());
    let db = open(Arc::clone(&hook) as Arc<dyn Fs>, opts(Background::Threads)).expect("open");
    db.put(b"a", b"1").expect("put");
    hook.set_hook(|ev| match ev {
        Ev::Create(p) if is_table(p) => panic!("planted by the test"),
        _ => Ok(()),
    });
    db.flush().expect_err("the flush panicked");
    let e = db.background_error().expect("a cause").to_string();
    assert!(e.contains("flush step panicked"), "{e}");
}
