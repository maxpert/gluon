//! Slice 018: background flush and compaction; the writer mutex covers only
//! the write (`the design notes`).
//!
//! Acceptance 1 (no write waits on a compaction), 2 (L0 drains) and 3
//! (stalls), plus the options, error, `close`/`Drop` and mode rules. Crash
//! scenarios are in `bg_crash.rs`, the concurrency stress in
//! `bg_stress.rs`. The seam that holds background work at a chosen point is
//! `HookFs` (`bg_util/mod.rs`).
//!
//! maintainer rulings these tests pin:
//! - `Background::Manual`: no worker threads; sealed memtables and triggered
//!   compactions wait for `run_background_once`. These tests never let a
//!   write reach a stall in this mode. `flush()` and `compact()` run
//!   synchronously on the caller's thread, as in `Inline`.
//! - `Db::shape()` (`#[doc(hidden)]`) reports sealed memtables and tables and
//!   bytes per level of the current version.
//! - `Options::legacy_runs()`, which these tests start from, is `Inline`
//!   (the default until slice DEF1; now `Threads`).
//! - The effective L0 stop trigger is
//!   `max(l0_stop_trigger, l0_compaction_trigger)`; only 0 is rejected.
//! - A write that must seal the memtable while `imms == max_imms` waits.
//! - `flush()` in `Threads` returns once every earlier write is in a synced
//!   table with its edit synced (every sealed memtable flushed), without
//!   waiting for the compactions that follow. `compact()` in `Threads`
//!   returns once the L0 -> L1 step is done and no trigger fires.
//! - `close()` returns the poison error if a background step failed, and
//!   `Ok` after joining the workers otherwise; `Drop` ignores errors.

mod bg_util;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use bg_util::*;
use gluon_storage::db::{Background, LsmShape};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Error, Options, WriteBatch};

const SHORT: Duration = Duration::from_secs(10);
const LONG: Duration = Duration::from_secs(60);

fn injected() -> std::io::Error {
    std::io::Error::other("injected table sync failure")
}

/// Every level from L1 down is within its target size, and L0 below its
/// trigger: no compaction trigger fires (requirement 4).
fn quiescent(s: &LsmShape, o: &Options) -> bool {
    if s.imms != 0 || l0(s) >= o.l0_compaction_trigger {
        return false;
    }
    let mut target = o.level_base_bytes;
    for (l, &bytes) in s.bytes.iter().enumerate().skip(1) {
        if l > 1 {
            target = target.saturating_mul(o.level_multiplier);
        }
        if bytes > target {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Options

/// Rulings: `legacy_runs()` keeps the mode `Inline` (existing tests stay
/// deterministic), `max_imms` 2 and `l0_stop_trigger` 12.
#[test]
fn options_default_to_inline_two_imms_and_l0_stop_at_twelve() {
    let o = Options::legacy_runs();
    assert_eq!(o.background, Background::Inline);
    assert_eq!(o.max_imms, 2);
    assert_eq!(o.l0_stop_trigger, 12);
}

/// With `max_imms` 0 every write would wait forever for a flush that never
/// frees a slot, and with `l0_stop_trigger` 0 every write would wait for an
/// L0 below zero tables: both are `InvalidArgument`. The smallest values
/// that make sense open, and so does a stop trigger below the compaction
/// trigger (it is raised to it, as RocksDB sanitises).
#[test]
fn options_reject_zero_max_imms_and_zero_l0_stop_trigger() {
    for (name, o) in [
        ("max_imms 0", {
            let mut o = base(Background::Inline);
            o.max_imms = 0;
            o
        }),
        ("l0_stop_trigger 0", {
            let mut o = base(Background::Inline);
            o.l0_stop_trigger = 0;
            o
        }),
    ] {
        let r = open(Arc::new(SimFs::new()), o);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{name}: {:?}",
            r.err()
        );
    }
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let o = {
            let mut o = base(mode);
            o.max_imms = 1;
            o.l0_compaction_trigger = 4;
            o.l0_stop_trigger = 4;
            o
        };
        let db = open(Arc::new(SimFs::new()), o)
            .unwrap_or_else(|e| panic!("{mode:?}: max_imms 1, stop = trigger: {e}"));
        db.put(b"k", b"v").unwrap();
        within("close", SHORT, move || db.close()).unwrap();
        let o = {
            let mut o = base(mode);
            o.l0_compaction_trigger = 4;
            o.l0_stop_trigger = 2;
            o
        };
        let db = open(Arc::new(SimFs::new()), o)
            .unwrap_or_else(|e| panic!("{mode:?}: stop below the trigger: {e}"));
        within("close", SHORT, move || db.close()).unwrap();
    }
}

/// Problem 2 ruling: with `l0_compaction_trigger` 64 and the default stop
/// trigger 12, the effective stop trigger is 64. Writes go on while L0
/// grows well past 12 (no compaction fires below 64), with no deadlock.
#[test]
fn a_stop_trigger_below_the_compaction_trigger_is_raised_to_it() {
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 4 << 10;
        o.l0_compaction_trigger = 64;
        o.max_imms = 2;
        o
    };
    assert_eq!(opts.l0_stop_trigger, 12);
    let db = Arc::new(open(Arc::new(SimFs::new()), opts).unwrap());
    let d = Arc::clone(&db);
    let m = within(
        "writes past 12 L0 tables with the compaction trigger at 64",
        LONG,
        move || {
            let mut m = Model::new();
            // Entries of 406 B plus the memtable's overhead: from 11 per
            // memtable (no overhead) down to 6 (300 B of overhead), so 300
            // writes seal between 27 and 50 memtables.
            for i in 0..300u32 {
                let k = format!("k{i:05}").into_bytes();
                let v = value(&format!("v{i}"), 400);
                d.put(&k, &v).unwrap();
                m.insert(k, v);
            }
            m
        },
    );
    let d2 = Arc::clone(&db);
    assert!(
        wait_until(LONG, move || d2.shape().imms == 0),
        "flushes never finished: {:?}",
        db.shape()
    );
    let s = db.shape();
    assert!(
        (20..64).contains(&l0(&s)),
        "L0 should hold every flushed table, past 12 and below 64: {s:?}"
    );
    assert_db_eq(&db, &m, &[], "stop trigger raised");
    let db = Arc::try_unwrap(db).expect("no other handle");
    within("close", LONG, move || db.close()).unwrap();
}

// ---------------------------------------------------------------------------
// Acceptance 1: no write waits on a compaction

/// Where the compaction is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hold {
    /// Its first read of an input table: the merge has started.
    InputRead,
    /// The sync of its first output table.
    OutputSync,
    /// The manifest append of its edit: outputs synced, edit not written.
    ManifestEdit,
    /// The removal of its first input: edit synced and installed.
    InputRemove,
}

/// `n` keys, each set to a value tagged with `round`.
fn load_round(db: &Db, m: &mut Model, round: u32, n: u32, vlen: usize) {
    for i in 0..n {
        let k = format!("key{i:05}").into_bytes();
        let v = value(&format!("r{round}-{i}"), vlen);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
}

/// Acceptance 1. Three L0 tables of about 300 KiB, a fourth flushed to
/// reach the trigger, and the compaction held at `hold`. While it is held,
/// writes (unsynced and synced), `sync_wal`, memtable reads and a snapshot
/// all complete, and the compaction is still held when they have. Then the
/// compaction finishes and every write is there.
///
/// Canary: with compaction under the writer mutex (the pre-018 inline
/// path), the first put waits for the held compaction and this fails on
/// its hang guard.
fn no_write_waits_on_a_compaction(hold: Hold) {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.block_bytes = 4096;
        o.table_bytes = 64 << 10;
        o.l0_compaction_trigger = 4;
        o
    };
    let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
    let mut m = Model::new();
    for round in 0..3 {
        load_round(&db, &mut m, round, 2000, 150);
        db.flush().unwrap();
    }
    let pre: Vec<PathBuf> = table_files(&*fs);
    assert_eq!(
        pre.len(),
        3,
        "three flushes below the trigger give three tables: {pre:?}"
    );
    load_round(&db, &mut m, 3, 2000, 150);

    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let started = Arc::new(AtomicBool::new(false));
    {
        let gate = Arc::clone(&gate);
        let started = Arc::clone(&started);
        fs.set_hook(move |ev| {
            let input = pre.iter().any(|p| p.as_path() == ev.path());
            let held = match (hold, ev) {
                (Hold::InputRead, Ev::Read { offset: 0, .. }) => input,
                (Hold::OutputSync, Ev::Sync(p)) => {
                    is_table(p) && !input && started.load(Ordering::SeqCst)
                }
                (Hold::ManifestEdit, Ev::Append { path, .. }) => {
                    is_manifest(path) && started.load(Ordering::SeqCst)
                }
                (Hold::InputRemove, Ev::Remove(_)) => input,
                _ => false,
            };
            if input && matches!(ev, Ev::Read { .. }) {
                started.store(true, Ordering::SeqCst);
            }
            if held {
                gate.pass();
            }
            Ok(())
        });
    }

    // The fourth table reaches the trigger.
    let flusher: JoinHandle<gluon_storage::Result<()>> = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.flush())
    };
    assert!(
        gate.wait_waiters(1, LONG),
        "{hold:?}: the compaction never reached the hold point"
    );

    let db2 = Arc::clone(&db);
    let added = within(
        &format!("{hold:?}: writes while a compaction is held"),
        SHORT,
        move || {
            let mut added = Model::new();
            for i in 0..200 {
                let k = format!("new{i:04}").into_bytes();
                let v = value(&format!("new-{i}"), 100);
                db2.put(&k, &v).unwrap();
                added.insert(k, v);
            }
            let mut b = WriteBatch::new();
            b.put(b"synced", b"yes").delete(b"new0001");
            db2.write(&b, true).unwrap();
            added.insert(b"synced".to_vec(), b"yes".to_vec());
            added.remove(b"new0001".as_slice());
            db2.sync_wal().unwrap();
            // Memtable reads only: a table read could meet the gate.
            assert_eq!(
                db2.get(b"new0000").unwrap(),
                added.get(b"new0000".as_slice()).cloned()
            );
            assert_eq!(db2.get(b"new0001").unwrap(), None);
            let s = db2.snapshot();
            assert_eq!(db2.get_at(&s, b"synced").unwrap(), Some(b"yes".to_vec()));
            added
        },
    );
    assert!(
        !gate.is_open() && gate.waiting() >= 1,
        "{hold:?}: the compaction must still be held when the writes return"
    );

    gate.open();
    within("flush, once the compaction is released", LONG, move || {
        flusher.join().expect("flush thread panicked")
    })
    .unwrap_or_else(|e| panic!("{hold:?}: flush: {e}"));
    let d2 = Arc::clone(&db);
    let o2 = opts.clone();
    assert!(
        wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
        "{hold:?}: background work never settled: {:?}",
        db.shape()
    );
    m.extend(added);
    m.remove(b"new0001".as_slice());
    assert_db_eq(&db, &m, &[b"new0001".to_vec()], &format!("{hold:?}"));
    let db = Arc::try_unwrap(db).expect("no other handle");
    within("close", LONG, move || db.close()).unwrap();
}

#[test]
fn no_write_waits_on_a_compaction_held_at_its_first_input_read() {
    no_write_waits_on_a_compaction(Hold::InputRead);
}

#[test]
fn no_write_waits_on_a_compaction_held_at_its_output_sync() {
    no_write_waits_on_a_compaction(Hold::OutputSync);
}

#[test]
fn no_write_waits_on_a_compaction_held_before_its_manifest_edit() {
    no_write_waits_on_a_compaction(Hold::ManifestEdit);
}

#[test]
fn no_write_waits_on_a_compaction_held_while_deleting_its_inputs() {
    no_write_waits_on_a_compaction(Hold::InputRemove);
}

/// Requirement 1 for flushes: with the first flush held at its table sync,
/// writes go on into the new memtable and through one more memtable switch
/// (2 sealed memtables, below `max_imms` 3), and the flush is still held
/// when they return. The measured writes start once the flush is held.
#[test]
fn no_write_waits_on_a_flush_below_max_imms() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 16 << 10;
        o.max_imms = 3;
        o.l0_compaction_trigger = 100;
        o.l0_stop_trigger = 200;
        o
    };
    let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Sync(p) if is_table(p)) {
                gate.pass();
            }
            Ok(())
        });
    }
    let put = |db: &Db, m: &mut Model, i: &mut u32| {
        let k = format!("k{:05}", *i).into_bytes();
        let v = value(&format!("v{i}"), 200);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        *i += 1;
    };
    // Until the first memtable is sealed. One put seals at most one
    // memtable, and its flush cannot finish while the gate is closed.
    let d = Arc::clone(&db);
    let (m, i) = within("writes until the first seal", SHORT, move || {
        let (mut m, mut i) = (Model::new(), 0u32);
        while d.shape().imms == 0 {
            assert!(i < 2000, "no memtable was sealed after {i} writes of 210 B");
            put(&d, &mut m, &mut i);
        }
        (m, i)
    });
    assert_eq!(db.shape().imms, 1, "after the first seal: {:?}", db.shape());
    // No write runs until the flush is held, so the measured writes always
    // start from exactly 1 sealed memtable, however slow the flush thread.
    // (Writing on while it is slow to reach the gate could seal `max_imms`
    // memtables first, and then a write rightly waits.)
    assert!(
        gate.wait_waiters(1, LONG),
        "the first flush never reached its table sync: {:?}",
        db.shape()
    );
    // 80 more: at most 16 KiB / 210 B < 79 fit in one memtable, so at
    // least one more switch; each entry costs under 310 B, so at most one.
    // That makes 2 sealed memtables, below `max_imms` 3: none may wait.
    let d = Arc::clone(&db);
    let m = within("writes while a flush is held", SHORT, move || {
        let (mut m, mut i) = (m, i);
        for _ in 0..80 {
            put(&d, &mut m, &mut i);
        }
        m
    });
    assert!(
        !gate.is_open() && gate.waiting() >= 1,
        "the flush must still be held when the writes return"
    );
    let s = db.shape();
    assert_eq!(s.imms, 2, "sealed memtables while the flush is held: {s:?}");
    gate.open();
    let (d2, o2) = (Arc::clone(&db), opts.clone());
    assert!(
        wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
        "flushes never finished: {:?}",
        db.shape()
    );
    assert_db_eq(&db, &m, &[], "after the held flush");
}

/// F2 ruling 3 with background compaction: a snapshot taken before a
/// compaction starts, and one taken while it is held, both read what they
/// saw once it has finished, and so does one taken with none live.
#[test]
fn snapshots_taken_around_a_held_compaction_read_what_they_saw() {
    for with_old_snapshot in [true, false] {
        let ctx = format!("snapshot live before the compaction: {with_old_snapshot}");
        let sim = SimFs::new();
        let fs = HookFs::over(&sim);
        let opts = {
            let mut o = base(Background::Threads);
            o.l0_compaction_trigger = 2;
            o
        };
        let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
        db.put(b"a", b"1").unwrap();
        db.put(b"gone", b"x").unwrap();
        db.flush().unwrap();
        let s0 = with_old_snapshot.then(|| db.snapshot());
        let pre = table_files(&*fs);
        assert_eq!(pre.len(), 1, "{ctx}: {pre:?}");
        db.put(b"a", b"2").unwrap();
        db.delete(b"gone").unwrap();

        let gate = Gate::new();
        let _open = OpenOnDrop(Arc::clone(&gate));
        {
            let gate = Arc::clone(&gate);
            fs.set_hook(move |ev| {
                if matches!(ev, Ev::Read { .. }) && pre.iter().any(|p| p.as_path() == ev.path()) {
                    gate.pass();
                }
                Ok(())
            });
        }
        let flusher = {
            let db = Arc::clone(&db);
            thread::spawn(move || db.flush())
        };
        assert!(
            gate.wait_waiters(1, LONG),
            "{ctx}: the compaction never read its input"
        );
        let d = Arc::clone(&db);
        let s1 = within("snapshot while compaction is held", SHORT, move || {
            let s1 = d.snapshot();
            d.put(b"a", b"3").unwrap();
            d.put(b"gone", b"back").unwrap();
            s1
        });
        gate.open();
        flusher.join().unwrap().unwrap();
        let (d2, o2) = (Arc::clone(&db), opts.clone());
        assert!(
            wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
            "{ctx}: never settled"
        );
        // Push everything through one more compaction.
        db.flush().unwrap();
        db.compact().unwrap();
        let (d2, o2) = (Arc::clone(&db), opts.clone());
        assert!(
            wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
            "{ctx}: never settled"
        );
        if let Some(s0) = &s0 {
            assert_eq!(db.get_at(s0, b"a").unwrap(), Some(b"1".to_vec()), "{ctx}");
            assert_eq!(
                db.get_at(s0, b"gone").unwrap(),
                Some(b"x".to_vec()),
                "{ctx}"
            );
        }
        assert_eq!(db.get_at(&s1, b"a").unwrap(), Some(b"2".to_vec()), "{ctx}");
        assert_eq!(db.get_at(&s1, b"gone").unwrap(), None, "{ctx}");
        assert_eq!(
            db.scan_at(&s1, b"", None, usize::MAX).unwrap(),
            vec![(b"a".to_vec(), b"2".to_vec())],
            "{ctx}"
        );
        assert_eq!(db.get(b"a").unwrap(), Some(b"3".to_vec()), "{ctx}");
        assert_eq!(db.get(b"gone").unwrap(), Some(b"back".to_vec()), "{ctx}");
        drop((s0, s1));
    }
}

// ---------------------------------------------------------------------------
// Acceptance 2: L0 drains

/// Acceptance 2. A burst of writes with a small memtable, then nothing: the
/// workers flush every sealed memtable and compact until no trigger fires
/// (L0 below its trigger, every level within its target), with no further
/// writes or calls but `shape()`.
#[test]
fn l0_drains_below_the_trigger_after_a_burst_with_no_further_calls() {
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 4 << 10;
        o.block_bytes = 512;
        o.table_bytes = 8 << 10;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 32 << 10;
        o.level_multiplier = 4;
        o
    };
    let db = Arc::new(open(Arc::new(SimFs::new()), opts.clone()).unwrap());
    let mut rng = SimRng::new(0x018_0002);
    let mut m = Model::new();
    let mut max_l0 = 0;
    for i in 0..4000u32 {
        let k = format!("key{:04}", rng.below(800)).into_bytes();
        let v = value(&format!("v{i}"), 20 + rng.below(100) as usize);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        if i % 64 == 0 {
            max_l0 = max_l0.max(l0(&db.shape()));
        }
    }
    let (d2, o2) = (Arc::clone(&db), opts.clone());
    assert!(
        wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
        "L0 did not drain: {:?} (largest L0 seen {max_l0})",
        db.shape()
    );
    assert_db_eq(&db, &m, &[], "after the burst");
    let db = Arc::try_unwrap(db).expect("no other handle");
    within("close", LONG, move || db.close()).unwrap();
}

// ---------------------------------------------------------------------------
// Acceptance 3: stalls

/// Writers `0..n`, each putting `per` keys of its own (`w{w}-{i}`) with
/// values of `vlen` bytes, counting completed writes into `progress`. Each
/// returns its keys, values and seqs in order.
/// One acknowledged put: key, value, seq.
type Written = (Vec<u8>, Vec<u8>, Seq);

struct Writers {
    handles: Vec<JoinHandle<Vec<Written>>>,
    progress: Arc<AtomicU64>,
    total: u64,
}

fn spawn_writers(db: &Arc<Db>, n: u32, per: u32, vlen: usize) -> Writers {
    let progress = Arc::new(AtomicU64::new(0));
    let handles = (0..n)
        .map(|w| {
            let db = Arc::clone(db);
            let progress = Arc::clone(&progress);
            thread::spawn(move || {
                let mut out = Vec::with_capacity(per as usize);
                for i in 0..per {
                    let k = format!("w{w}-{i:05}").into_bytes();
                    let v = value(&format!("w{w}-{i}"), vlen);
                    let seq = db
                        .put(&k, &v)
                        .unwrap_or_else(|e| panic!("writer {w}, write {i}: {e}"));
                    out.push((k, v, seq));
                    progress.fetch_add(1, Ordering::SeqCst);
                }
                out
            })
        })
        .collect();
    Writers {
        handles,
        progress,
        total: u64::from(n) * u64::from(per),
    }
}

/// Joins the writers and checks that nothing was lost or reordered: each
/// writer's seqs increase, all seqs are distinct and contiguous, and every
/// key reads back its value. Returns the model.
fn join_writers(db: &Db, w: Writers, ctx: &str) -> Model {
    let mut m = Model::new();
    let mut seqs = Vec::new();
    for (i, h) in w.handles.into_iter().enumerate() {
        let out = within(
            &format!("{ctx}: writer {i} after release"),
            LONG,
            move || h.join().expect("writer panicked"),
        );
        for pair in out.windows(2) {
            assert!(
                pair[0].2 < pair[1].2,
                "{ctx}: writer {i} reordered: seq {} then {}",
                pair[0].2,
                pair[1].2
            );
        }
        for (k, v, s) in out {
            m.insert(k, v);
            seqs.push(s);
        }
    }
    seqs.sort_unstable();
    for pair in seqs.windows(2) {
        assert_eq!(
            pair[1],
            pair[0] + 1,
            "{ctx}: seqs not distinct and contiguous"
        );
    }
    assert_db_eq(db, &m, &[], ctx);
    m
}

/// Entries one memtable holds at most, if each charges at least its key
/// and value bytes.
fn per_memtable(memtable_bytes: usize, entry: usize) -> u64 {
    (memtable_bytes / entry) as u64 + 1
}

/// Acceptance 3, `max_imms` (3 here). Every flush is held at its table
/// sync. Two writers fill memtables and seal them, and then stall exactly
/// when a write must seal with `max_imms` sealed (never more), so within
/// `max_imms + 1` memtables' worth of writes. Reads go on during the stall. Once the flushes are
/// released, both writers finish, and no write is lost or reordered.
#[test]
fn writes_stall_at_max_imms_until_a_flush_finishes_then_proceed() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 8 << 10;
        o.max_imms = 3;
        o.l0_compaction_trigger = 100;
        o.l0_stop_trigger = 200;
        o
    };
    let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Sync(p) if is_table(p)) {
                gate.pass();
            }
            Ok(())
        });
    }
    // Keys "w0-00000" (8 B) and values of 200 B.
    let w = spawn_writers(&db, 2, 1000, 200);
    let mut max_imms = 0;
    let st = wait_stalled(&w.progress, w.total, 25, || {
        max_imms = max_imms.max(db.shape().imms);
    });
    let Stall::At(p) = st else {
        panic!(
            "all {} writes completed while every flush was held",
            w.total
        )
    };
    let bound = (opts.max_imms as u64 + 1) * per_memtable(opts.memtable_bytes, 208) + 2;
    assert!(
        p <= bound,
        "{p} writes completed with every flush held, above {bound}"
    );
    assert!(gate.waiting() >= 1, "no flush is held");
    let s = db.shape();
    assert!(
        s.imms == opts.max_imms && max_imms <= opts.max_imms,
        "sealed memtables during the stall: {s:?}, most seen {max_imms}"
    );
    let d = Arc::clone(&db);
    within("a read during the stall", SHORT, move || {
        assert_eq!(d.get(b"w0-00000").unwrap(), Some(value("w0-0", 200)));
    });
    gate.open();
    join_writers(&db, w, "max_imms stall");
    let (d2, o2) = (Arc::clone(&db), opts.clone());
    assert!(
        wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
        "flushes never finished: {:?}",
        db.shape()
    );
}

/// Acceptance 3, `l0_stop_trigger`, and acceptance 2 without flushes. One
/// L0 table exists; every compaction that reads it is held. Flushes go on,
/// so L0 grows to `l0_stop_trigger`, and then two writers stall, with the
/// compaction still held. Once it is released, both finish with no write
/// lost or reordered, and L0 drains below the trigger with no further
/// writes or flushes.
#[test]
fn writes_stall_at_l0_stop_trigger_until_compaction_catches_up_then_proceed() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 8 << 10;
        o.max_imms = 8;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 4;
        o
    };
    let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
    for i in 0..20u32 {
        db.put(format!("seed{i:02}").as_bytes(), b"x").unwrap();
    }
    db.flush().unwrap();
    // maintainer fix: the seed table only exists to hold a compaction on;
    // delete its keys so the final scan's model (the writers' keys) is exact.
    for i in 0..20u32 {
        db.delete(format!("seed{i:02}").as_bytes()).unwrap();
    }
    let pre = table_files(&*fs);
    assert_eq!(pre.len(), 1, "{pre:?}");
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Read { .. }) && pre.iter().any(|p| p.as_path() == ev.path()) {
                gate.pass();
            }
            Ok(())
        });
    }
    let w = spawn_writers(&db, 2, 1500, 200);
    let mut max_l0 = 0;
    let st = wait_stalled(&w.progress, w.total, 25, || {
        max_l0 = max_l0.max(l0(&db.shape()));
    });
    let Stall::At(p) = st else {
        panic!(
            "all {} writes completed with compaction held (largest L0 {max_l0})",
            w.total
        )
    };
    let s = db.shape();
    let bound = (opts.l0_stop_trigger + opts.max_imms + 2) as u64
        * per_memtable(opts.memtable_bytes, 208)
        + 2;
    assert!(p <= bound, "{p} writes completed, above {bound}: {s:?}");
    assert!(gate.waiting() >= 1, "the compaction is not held: {s:?}");
    assert!(
        l0(&s) >= opts.l0_stop_trigger,
        "writes stalled with L0 below the stop trigger: {s:?}"
    );
    gate.open();
    join_writers(&db, w, "L0 stop stall");
    let (d2, o2) = (Arc::clone(&db), opts.clone());
    assert!(
        wait_until(LONG, move || quiescent(&d2.shape(), &o2)),
        "L0 did not drain after the stall: {:?}",
        db.shape()
    );
}

// ---------------------------------------------------------------------------
// Requirement 7: errors

/// A failed background flush poisons the store: writers, including any
/// stalled at `max_imms`, get an error rather than waiting forever, later
/// writes are `Poisoned`, and reads still see every acknowledged write.
#[test]
fn a_failed_background_flush_poisons_threads_mode() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 8 << 10;
        o.max_imms = 2;
        o.l0_compaction_trigger = 100;
        o.l0_stop_trigger = 200;
        o
    };
    let db = Arc::new(open(fs.clone(), opts).unwrap());
    fs.set_hook(|ev| match ev {
        Ev::Sync(p) if is_table(p) => Err(injected()),
        _ => Ok(()),
    });
    let d = Arc::clone(&db);
    let (m, n) = within(
        "writes after a background flush failed",
        Duration::from_secs(30),
        move || {
            let mut m = Model::new();
            for i in 0..5000u32 {
                let k = format!("k{i:05}").into_bytes();
                let v = value(&format!("v{i}"), 200);
                match d.put(&k, &v) {
                    Ok(_) => {
                        m.insert(k, v);
                    }
                    Err(_) => return (m, i),
                }
            }
            panic!("5000 writes succeeded after every flush failed");
        },
    );
    let bound = 4 * per_memtable(8 << 10, 206) + 2;
    assert!(
        u64::from(n) <= bound,
        "the error surfaced only after {n} writes"
    );
    for sync in [false, true] {
        let mut b = WriteBatch::new();
        b.put(b"after", b"x");
        let r = db.write(&b, sync);
        assert!(matches!(r, Err(Error::Poisoned)), "sync={sync}: {r:?}");
    }
    assert!(db.sync_wal().is_err(), "sync_wal on a poisoned store");
    assert_db_eq(&db, &m, &[b"after".to_vec()], "reads after the failure");
    let db = Arc::try_unwrap(db).expect("no other handle");
    within("drop after a background failure", SHORT, move || drop(db));
}

/// In `Manual` mode a failed flush step returns its error, and the store is
/// poisoned: writes are `Poisoned`, later steps fail, reads still see every
/// acknowledged write. The same for a failed compaction step.
#[test]
fn a_failed_background_step_poisons_manual_mode() {
    for compaction in [false, true] {
        let ctx = if compaction { "compaction" } else { "flush" };
        let sim = SimFs::new();
        let fs = HookFs::over(&sim);
        let opts = {
            let mut o = base(Background::Manual);
            o.memtable_bytes = 4 << 10;
            o.max_imms = 6;
            o.l0_compaction_trigger = 2;
            o.l0_stop_trigger = 64;
            o
        };
        let db = open(fs.clone(), opts).unwrap();
        let mut m = Model::new();
        let mut i = 0u32;
        let mut fill = |db: &Db, m: &mut Model| {
            let start = i;
            while db.shape().imms == 0 {
                assert!(i - start < 1000, "{ctx}: the memtable never sealed");
                let k = format!("k{i:05}").into_bytes();
                let v = value(&format!("v{i}"), 100);
                db.put(&k, &v).unwrap();
                m.insert(k, v);
                i += 1;
            }
        };
        if compaction {
            for _ in 0..2 {
                fill(&db, &mut m);
                assert!(db.run_background_once().unwrap(), "{ctx}: flush step");
            }
            assert_eq!(l0(&db.shape()), 2, "{ctx}: {:?}", db.shape());
        } else {
            fill(&db, &mut m);
        }
        fs.set_hook(|ev| match ev {
            Ev::Sync(p) if is_table(p) => Err(injected()),
            _ => Ok(()),
        });
        let r = db.run_background_once();
        assert!(r.is_err(), "{ctx}: a step whose table sync fails: {r:?}");
        let r = db.put(b"after", b"x");
        assert!(matches!(r, Err(Error::Poisoned)), "{ctx}: put: {r:?}");
        assert!(db.run_background_once().is_err(), "{ctx}: a later step");
        assert_db_eq(&db, &m, &[b"after".to_vec()], ctx);
    }
}

// ---------------------------------------------------------------------------
// Requirement 6: modes, close and Drop

/// `close` and `Drop` join the workers: once either returns, nothing but
/// the test holds the file system, and the store reopens with every write.
#[test]
fn close_and_drop_join_the_workers() {
    for use_close in [true, false] {
        let ctx = if use_close { "close" } else { "drop" };
        let sim = Arc::new(SimFs::new());
        let opts = {
            let mut o = base(Background::Threads);
            o.memtable_bytes = 4 << 10;
            o.l0_compaction_trigger = 2;
            o
        };
        let db = open(sim.clone() as Arc<dyn Fs>, opts).unwrap();
        let mut m = Model::new();
        for i in 0..600u32 {
            let k = format!("k{:04}", i % 250).into_bytes();
            let v = value(&format!("v{i}"), 60);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        if use_close {
            within(ctx, LONG, move || db.close()).unwrap();
        } else {
            within(ctx, LONG, move || drop(db));
        }
        assert_eq!(
            Arc::strong_count(&sim),
            1,
            "{ctx}: something still holds the store's file system"
        );
        let db = open(sim.clone() as Arc<dyn Fs>, base(Background::Inline)).unwrap();
        assert_db_eq(&db, &m, &[], ctx);
    }
}

/// `Inline` keeps the pre-018 behaviour: every flush and compaction a write
/// triggers is done when it returns, so nothing is ever pending.
#[test]
fn inline_mode_leaves_no_background_work() {
    let opts = {
        let mut o = base(Background::Inline);
        o.memtable_bytes = 2 << 10;
        o.l0_compaction_trigger = 2;
        o.table_bytes = 4 << 10;
        o.level_base_bytes = 8 << 10;
        o.level_multiplier = 2;
        o
    };
    let db = open(Arc::new(SimFs::new()), opts.clone()).unwrap();
    let mut m = Model::new();
    for i in 0..600u32 {
        let k = format!("k{:04}", (i * 7) % 300).into_bytes();
        let v = value(&format!("v{i}"), 50);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        let s = db.shape();
        assert!(quiescent(&s, &opts), "write {i}: {s:?}");
        assert!(
            !db.run_background_once().unwrap(),
            "write {i}: pending work"
        );
    }
    assert_db_eq(&db, &m, &[], "inline");
}

/// `Manual` mode runs nothing until asked. Sealed memtables pile up, each
/// with its own WAL segment, and L0 stays empty; every
/// `run_background_once` that does work leaves the data unchanged; each
/// flush deletes its memtable's segment; draining ends with no sealed
/// memtable, L0 below the trigger and one segment.
#[test]
fn manual_mode_defers_flushes_and_compactions_until_asked() {
    let sim = SimFs::new();
    let opts = {
        let mut o = base(Background::Manual);
        o.memtable_bytes = 4 << 10;
        o.max_imms = 6;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 64;
        o
    };
    let db = open(Arc::new(sim.clone()), opts.clone()).unwrap();
    let mut m = Model::new();
    let mut i = 0u32;
    while db.shape().imms < 3 {
        assert!(i < 3000, "three memtables never sealed");
        let k = format!("k{:04}", i % 500).into_bytes();
        let v = value(&format!("v{i}"), 100);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        i += 1;
        let s = db.shape();
        assert_eq!(l0(&s), 0, "write {i}: a flush ran unasked: {s:?}");
        assert_eq!(
            log_files(&sim).len(),
            s.imms + 1,
            "write {i}: one WAL segment per memtable: {s:?}"
        );
    }
    assert_db_eq(&db, &m, &[], "three sealed memtables");
    for n in 1..=2 {
        assert!(db.run_background_once().unwrap(), "flush {n}");
        let s = db.shape();
        assert_eq!((s.imms, l0(&s)), (3 - n, n), "after flush {n}: {s:?}");
        assert_eq!(log_files(&sim).len(), s.imms + 1, "after flush {n}");
        assert_db_eq(&db, &m, &[], &format!("after flush {n}"));
    }
    let mut steps = 2;
    loop {
        assert!(steps < 100, "work never ran out");
        if !db.run_background_once().unwrap() {
            break;
        }
        steps += 1;
        assert_db_eq(&db, &m, &[], &format!("after step {steps}"));
    }
    assert!(
        steps >= 4,
        "three flushes and a compaction, got {steps} steps"
    );
    let s = db.shape();
    assert!(quiescent(&s, &opts), "{s:?}");
    assert_eq!(log_files(&sim).len(), 1, "{s:?}");
    assert!(!db.run_background_once().unwrap(), "nothing left");
}

/// Requirement 3: flush order is oldest sealed memtable first. `hot` is
/// set in the first sealed memtable and again in the second, and not in
/// the active one; after one flush step, reads still see the newer value,
/// and so does a store recovered from a power loss at that point (the
/// flush deleted only the older memtable's WAL segment).
#[test]
fn manual_flush_order_is_oldest_sealed_memtable_first() {
    let sim = SimFs::new();
    let opts = {
        let mut o = base(Background::Manual);
        o.memtable_bytes = 4 << 10;
        o.max_imms = 6;
        o.l0_compaction_trigger = 8;
        o.l0_stop_trigger = 64;
        o
    };
    let db = open(Arc::new(sim.clone()), opts.clone()).unwrap();
    let mut m = Model::new();
    let mut i = 0u32;
    for (round, hot) in [(1usize, b"a1"), (2, b"a2")] {
        db.put(b"hot", hot).unwrap();
        m.insert(b"hot".to_vec(), hot.to_vec());
        while db.shape().imms < round {
            assert!(i < 3000, "memtable {round} never sealed");
            let k = format!("filler{i:05}").into_bytes();
            let v = value(&format!("v{i}"), 100);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
            i += 1;
        }
    }
    db.sync_wal().unwrap();
    assert_eq!(db.get(b"hot").unwrap(), Some(b"a2".to_vec()));
    assert!(db.run_background_once().unwrap(), "first flush");
    let s = db.shape();
    assert_eq!((s.imms, l0(&s)), (1, 1), "{s:?}");
    assert_eq!(
        db.get(b"hot").unwrap(),
        Some(b"a2".to_vec()),
        "the newer sealed memtable was flushed first"
    );
    assert_db_eq(&db, &m, &[], "after the first flush");

    let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(18));
    drop(db);
    let db = open(Arc::new(img), opts).unwrap();
    assert_db_eq(&db, &m, &[], "recovered after the first flush");
    drain(&db, 100, "after recovery");
    assert_db_eq(&db, &m, &[], "recovered and drained");
}

/// Requirement 4 in `Manual` mode: random writes with the work run now and
/// then; draining always ends with no trigger firing, and the data
/// unchanged.
#[test]
fn manual_drain_ends_with_no_trigger_firing() {
    let opts = {
        let mut o = base(Background::Manual);
        o.memtable_bytes = 2 << 10;
        o.block_bytes = 256;
        o.table_bytes = 2 << 10;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8 << 10;
        o.level_multiplier = 2;
        o.max_imms = 6;
        o.l0_stop_trigger = 64;
        o
    };
    let db = open(Arc::new(SimFs::new()), opts.clone()).unwrap();
    let mut rng = SimRng::new(0x018_0004);
    let mut m = Model::new();
    for i in 0..3000u32 {
        let k = format!("k{:04}", rng.below(600)).into_bytes();
        if rng.chance(1, 6) {
            db.delete(&k).unwrap();
            m.remove(&k);
        } else {
            let v = value(&format!("v{i}"), rng.below(120) as usize);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        while db.shape().imms >= 4 {
            assert!(db.run_background_once().unwrap(), "write {i}: imms pending");
        }
        if rng.chance(1, 200) {
            drain(&db, 1000, &format!("write {i}"));
            let s = db.shape();
            assert!(quiescent(&s, &opts), "write {i}: {s:?}");
            assert_db_eq(&db, &m, &[], &format!("drained at write {i}"));
        }
    }
    drain(&db, 1000, "end");
    let s = db.shape();
    assert!(quiescent(&s, &opts), "{s:?}");
    assert!(s.tables.len() > 2, "data never reached L2: {s:?}");
    assert_db_eq(&db, &m, &[], "end");
}

// ---------------------------------------------------------------------------
// Problem 4 rulings: flush, compact and close semantics

/// `flush()` in `Threads` returns once every write before it is in a
/// synced table with its edit synced (every sealed memtable flushed), and
/// does not wait for the compactions that follow: here every compaction is
/// held at its first input read for the whole call. A power loss right
/// after it returns keeps every write, though none was synced.
#[test]
fn threads_flush_makes_earlier_writes_durable_without_waiting_for_compactions() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.memtable_bytes = 4 << 10;
        o.max_imms = 4;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 64;
        o
    };
    let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Read { path, offset: 0, .. } if is_table(path)) {
                gate.pass();
            }
            Ok(())
        });
    }
    let d = Arc::clone(&db);
    let m = within("writes and flush with compactions held", SHORT, move || {
        let mut m = Model::new();
        // About 3 to 6 memtables' worth: L0 reaches the trigger.
        for i in 0..150u32 {
            let k = format!("k{i:05}").into_bytes();
            let v = value(&format!("v{i}"), 100);
            d.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        d.flush().unwrap();
        m
    });
    assert!(!gate.is_open(), "the gate opened early");
    let s = db.shape();
    assert_eq!(s.imms, 0, "flush returned with sealed memtables: {s:?}");
    assert!(
        l0(&s) >= opts.l0_compaction_trigger,
        "no compaction should have finished: {s:?}"
    );
    assert!(
        gate.wait_waiters(1, LONG),
        "a compaction is due but never started: {s:?}"
    );
    let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(0x18f1));
    gate.open();
    let db = Arc::try_unwrap(db).expect("no other handle");
    within("drop after the crash", LONG, move || drop(db));
    let db = open(Arc::new(img), base(Background::Inline)).unwrap();
    assert_db_eq(&db, &m, &[], "recovered after flush() returned");
}

/// `compact()` in `Threads` is synchronous from the caller's view: when it
/// returns, the L0 -> L1 step is done (L0 empty, with no writes meanwhile)
/// and no compaction trigger fires.
#[test]
fn threads_compact_returns_once_l0_is_compacted_and_no_trigger_fires() {
    let opts = {
        let mut o = base(Background::Threads);
        o.block_bytes = 512;
        o.table_bytes = 4 << 10;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 8 << 10;
        o.level_multiplier = 2;
        o
    };
    let db = open(Arc::new(SimFs::new()), opts.clone()).unwrap();
    let mut m = Model::new();
    for round in 0..2u32 {
        for i in 0..1500u32 {
            let k = format!("k{:05}", (i * 7 + round) % 2000).into_bytes();
            let v = value(&format!("r{round}-{i}"), 40);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        db.flush().unwrap();
    }
    db.compact().unwrap();
    let s = db.shape();
    assert_eq!(
        l0(&s),
        0,
        "compact() returned before L0 was compacted: {s:?}"
    );
    assert!(
        quiescent(&s, &opts),
        "compact() returned with a trigger firing: {s:?}"
    );
    assert!(s.tables.len() > 2, "data never went below L1: {s:?}");
    assert_db_eq(&db, &m, &[], "after compact()");
    within("close", LONG, move || db.close()).unwrap();
}

/// `flush()` and `compact()` in `Manual` run synchronously on the caller's
/// thread, as in `Inline`: `flush()` flushes every sealed memtable (oldest
/// first) and the active one and runs the compactions the triggers ask
/// for; `compact()` compacts L0 and whatever the triggers ask for. Either
/// way nothing is left for `run_background_once`.
#[test]
fn manual_flush_and_compact_run_synchronously_like_inline() {
    let sim = SimFs::new();
    let opts = {
        let mut o = base(Background::Manual);
        o.memtable_bytes = 4 << 10;
        o.max_imms = 6;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 64;
        o
    };
    let db = open(Arc::new(sim.clone()), opts.clone()).unwrap();
    let mut m = Model::new();
    let mut i = 0u32;
    let mut put = |db: &Db, m: &mut Model| {
        let k = format!("k{:04}", i % 400).into_bytes();
        let v = value(&format!("v{i}"), 100);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        i += 1;
    };
    while db.shape().imms < 2 {
        put(&db, &mut m);
    }
    for _ in 0..5 {
        put(&db, &mut m);
    }
    db.flush().unwrap();
    let s = db.shape();
    assert!(quiescent(&s, &opts), "after flush(): {s:?}");
    assert!(
        !db.run_background_once().unwrap(),
        "work left after flush()"
    );
    assert_db_eq(&db, &m, &[], "after flush()");

    let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(0x18c0));
    drop(db);
    let db = open(Arc::new(img), opts.clone()).unwrap();
    assert_db_eq(&db, &m, &[], "recovered after flush()");

    // At least one L0 table below the trigger, then compact().
    for _ in 0..3 {
        if l0(&db.shape()) > 0 {
            break;
        }
        for _ in 0..5 {
            put(&db, &mut m);
        }
        db.flush().unwrap();
    }
    assert!(l0(&db.shape()) > 0, "{:?}", db.shape());
    db.compact().unwrap();
    let s = db.shape();
    assert!(
        l0(&s) == 0 && quiescent(&s, &opts),
        "after compact(): {s:?}"
    );
    assert!(
        !db.run_background_once().unwrap(),
        "work left after compact()"
    );
    assert_db_eq(&db, &m, &[], "after compact()");
}

/// `close()` returns the poison error when a background step failed, even
/// if no write saw it (`Drop` ignores it). In `Threads` the failure is a
/// worker's flush; in `Manual` a `run_background_once` step's.
#[test]
fn close_returns_the_error_of_a_failed_background_step() {
    for mode in [Background::Threads, Background::Manual] {
        let sim = SimFs::new();
        let fs = HookFs::over(&sim);
        let opts = {
            let mut o = base(mode);
            o.memtable_bytes = 4 << 10;
            o.max_imms = 4;
            o.l0_compaction_trigger = 100;
            o.l0_stop_trigger = 200;
            o
        };
        let db = Arc::new(open(fs.clone(), opts).unwrap());
        let failed = Arc::new(AtomicBool::new(false));
        {
            let failed = Arc::clone(&failed);
            fs.set_hook(move |ev| match ev {
                Ev::Sync(p) if is_table(p) => {
                    failed.store(true, Ordering::SeqCst);
                    Err(injected())
                }
                _ => Ok(()),
            });
        }
        let d = Arc::clone(&db);
        within(
            &format!("{mode:?}: writes until a seal"),
            SHORT,
            move || {
                let mut i = 0u32;
                while d.shape().imms == 0 {
                    assert!(i < 3000, "no memtable sealed");
                    if d.put(format!("k{i:05}").as_bytes(), &[7; 100]).is_err() {
                        break;
                    }
                    i += 1;
                }
            },
        );
        if mode == Background::Manual {
            assert!(db.run_background_once().is_err(), "the failing step");
        }
        let f = Arc::clone(&failed);
        assert!(
            wait_until(LONG, move || f.load(Ordering::SeqCst)),
            "{mode:?}: no background flush ran"
        );
        let db = Arc::try_unwrap(db).expect("no other handle");
        let r = within(&format!("{mode:?}: close"), LONG, move || db.close());
        assert!(
            r.is_err(),
            "{mode:?}: close() after a failed background step: {r:?}"
        );
    }
}
