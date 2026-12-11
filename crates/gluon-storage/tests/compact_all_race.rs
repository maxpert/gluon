//! Fix: `compact_all` left a bottom tombstone when another compaction
//! drained a level before its step reached it.
//!
//! `compact_all` skips a step whose level is empty. Before the fix the
//! compaction slot was only claimed per step, so another compaction could
//! start between `compact_all`'s flush and its first step (or between two
//! steps). A triggered L0 → L1 compaction takes every L0 table but only the
//! L1 tables they overlap. It then left L0 empty, `compact_all` skipped its
//! L0 step, and the L1 tables nothing overlapped were never rewritten by a
//! bottom merge: a tombstone and the version it shadows, kept while a
//! snapshot was live, stayed in the bottom level after the snapshot was
//! gone. Reads were right (the tombstone still hid the version beneath it,
//! in the same table); the store was not fully compacted.
//!
//! Both tests build L1 = [A, Z]: A holds `a*` keys, Z holds `z*` keys with
//! `z1`'s tombstone over an older value (a snapshot was live when Z was
//! written). The snapshot is then dropped, so a bottom merge drops both.
//!
//! - `manual_*` is deterministic: in `Manual` mode `compact_all` runs its
//!   own flush, and that flush deletes the old WAL segment on the caller's
//!   thread after its install, before the first step. The hook runs
//!   `run_background_once` on another thread right there and joins it. It
//!   is the interleaving the bug needs, every time.
//! - `threads_a_background_step_*` holds a background compaction while
//!   `compact_all` flushes and waits for the slot, then lets it finish: the
//!   worker loops straight into its next pick (L0 is at the trigger
//!   again). The passing case is deterministic. Without the fix a round
//!   fails only if the worker wins the state lock against `compact_all`:
//!   18% of rounds in the review's measurement, 40% in the fix's (30 runs
//!   of the old code, all failed, by round 6 at the latest). So the test
//!   runs [`ROUNDS`] rounds, each on a fresh store; at 18% the old code
//!   passes all of them with probability 0.82^32, about 0.2%. It cannot be
//!   made deterministic with `HookFs` alone: between `compact_all`'s flush
//!   install and its first claim, neither thread does file I/O or waits on
//!   anything the test controls; both are woken by the same notification.
//!
//! `threads_a_writer_stalled_*` (review finding L1) checks the order in
//! which `compact_all` sets its floor: only once it holds the writer mutex.
//! A writer stalled on L0's stop trigger holds that mutex while it waits
//! for a background compaction; a floor set before `compact_all` takes the
//! mutex would hold that compaction back, and neither would ever finish.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_log, is_table, wait_until, within};
use compact_all_util::*;
use flush_drop_util::show;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options};

const LONG: Duration = Duration::from_secs(60);

/// Rounds of `threads_a_background_step_*`; see the module docs.
const ROUNDS: u32 = 32;

fn options(mode: Background) -> Options {
    Options {
        memtable_bytes: 1 << 20,
        block_bytes: 256,
        table_bytes: 1 << 20,
        // Two L0 tables trigger an L0 → L1 compaction.
        l0_compaction_trigger: 2,
        l0_stop_trigger: 10_000,
        // No level is ever over its target: only L0's count triggers.
        level_base_bytes: 1 << 40,
        level_multiplier: 16,
        block_cache_bytes: 0,
        background: mode,
        max_imms: 8,
        ..Options::default()
    }
}

fn a(i: u32) -> Vec<u8> {
    format!("a{i:03}").into_bytes()
}

/// L1 = [A, Z] as the module docs say; L0 and the memtable empty, no
/// snapshot live. `compact()` runs on the caller's thread in every mode.
fn build_l1(db: &Db) {
    for i in 0..10 {
        db.put(&a(i), b"a-first").unwrap();
    }
    db.flush().unwrap();
    db.compact().unwrap();

    db.put(b"z1", b"z1-old").unwrap();
    let snap = db.snapshot();
    db.delete(b"z1").unwrap();
    db.put(b"z2", b"z2").unwrap();
    db.flush().unwrap();
    // L0 (z keys) into L1: it overlaps nothing there, so A is untouched
    // and the snapshot keeps both of z1's versions.
    db.compact().unwrap();
    drop(snap);

    let s = db.shape();
    assert_eq!(non_empty(&s), [1], "fixture: {s:?}");
    assert_eq!(s.tables[1], 2, "fixture: L1 = [A, Z]: {s:?}");
}

/// After `compact_all` with no snapshot live: one level, every key once,
/// no tombstone, and the reads right.
fn check_fully_compacted(db: &Db, raw: &Arc<dyn Fs>, ctx: &str) {
    let s = db.shape();
    let levels = non_empty(&s);
    assert_eq!(
        levels.len(),
        1,
        "{ctx}: tables in more than one level: {s:?}"
    );
    let (entries, metas) = level_entries(raw, levels[0]);
    check_sorted_disjoint(&metas, ctx);
    for e in &entries {
        assert!(
            e.value.is_some(),
            "{ctx}: tombstone {}@{} left in the bottom level L{} with no snapshot live: {s:?}",
            show(&e.key),
            e.seq,
            levels[0]
        );
    }
    for w in entries.windows(2) {
        assert!(
            w[0].key != w[1].key,
            "{ctx}: {} holds a shadowed version @{} beside @{} with no snapshot live",
            show(&w[1].key),
            w[1].seq,
            w[0].seq
        );
    }
    assert_eq!(db.get(b"z1").unwrap(), None, "{ctx}: z1");
    assert_eq!(
        db.get(b"z2").unwrap().as_deref(),
        Some(&b"z2"[..]),
        "{ctx}: z2"
    );
    for i in 0..10 {
        assert!(db.get(&a(i)).unwrap().is_some(), "{ctx}: {}", show(&a(i)));
    }
}

#[test]
fn manual_a_background_step_between_the_flush_and_the_first_step() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let db = Arc::new(Db::open(fs, dir(), options(Background::Manual)).expect("open"));
    build_l1(&db);

    // One L0 table of `a` keys, and an `a` key in the memtable: the flush
    // `compact_all` runs makes L0 reach the trigger.
    db.put(&a(0), b"a-second").unwrap();
    db.flush().unwrap();
    db.put(&a(1), b"a-third").unwrap();
    assert_eq!(db.shape().tables, [1, 2], "fixture");

    let weak: Weak<Db> = Arc::downgrade(&db);
    let fired = Arc::new(AtomicBool::new(false));
    let ran: Arc<Mutex<Option<bool>>> = Arc::new(Mutex::new(None));
    let caller = thread::current().id();
    {
        let (fired, ran) = (Arc::clone(&fired), Arc::clone(&ran));
        // The first WAL segment removal on this thread: `compact_all`'s
        // flush, after its install, before the first step.
        hook.set_hook(move |ev| {
            if let Ev::Remove(p) = ev
                && is_log(p)
                && thread::current().id() == caller
                && !fired.swap(true, Ordering::SeqCst)
            {
                let db = weak.upgrade().expect("db alive");
                let r = thread::spawn(move || db.run_background_once())
                    .join()
                    .expect("run_background_once thread");
                *ran.lock().unwrap() = Some(r.expect("run_background_once"));
            }
            Ok(())
        });
    }
    db.compact_all().expect("compact_all");
    hook.clear_hook();
    assert!(fired.load(Ordering::SeqCst), "the hook never fired");
    let ran = *ran.lock().unwrap();
    check_fully_compacted(
        &db,
        &raw,
        &format!("manual (run_background_once in the window returned {ran:?})"),
    );
}

#[test]
fn threads_a_background_step_between_the_flush_and_the_first_step() {
    for round in 0..ROUNDS {
        threads_round(round);
    }
}

fn threads_round(round: u32) {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let db = Arc::new(Db::open(fs, dir(), options(Background::Threads)).expect("open"));
    build_l1(&db);

    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        // Every table the compaction worker creates waits for the gate.
        hook.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_table(p)
                && thread::current().name() == Some("gluon-compact")
            {
                gate.pass();
            }
            Ok(())
        });
    }

    // Two flushes of `a` keys: the worker claims L0 + A and is held.
    for n in 0..2u32 {
        db.put(&a(n), format!("a-bg-{n}").as_bytes()).unwrap();
        db.flush().unwrap();
    }
    assert!(
        gate.wait_waiters(1, LONG),
        "the background compaction did not start"
    );
    // One more L0 table while it is held, and an `a` key in the memtable
    // for `compact_all`'s own flush: L0 is at the trigger again once the
    // held compaction ends.
    db.put(&a(2), b"a-bg-2").unwrap();
    db.flush().unwrap();
    db.put(&a(3), b"a-last").unwrap();

    let c = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.compact_all())
    };
    // `compact_all`'s flush runs beside the held compaction; then it waits
    // for the slot.
    assert!(
        wait_until(LONG, || db.shape().tables.first().copied() == Some(4)),
        "compact_all's flush did not finish: {:?}",
        db.shape()
    );
    gate.open();
    let r = within("compact_all", LONG, move || {
        c.join().expect("compact_all thread")
    });
    r.expect("compact_all");
    hook.clear_hook();
    // Let the worker settle, so the check reads a quiet store.
    db.compact().expect("compact");
    check_fully_compacted(&db, &raw, &format!("threads round {round}"));
}

#[test]
fn threads_a_writer_stalled_on_l0_does_not_deadlock_compact_all() {
    const BOUND: Duration = Duration::from_secs(20);
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let opts = Options {
        l0_compaction_trigger: 2,
        l0_stop_trigger: 3,
        ..options(Background::Threads)
    };

    // L1 with no level over its target, then closed.
    {
        let db = Db::open(Arc::clone(&fs), dir(), opts.clone()).expect("open");
        for i in 0..20 {
            db.put(&a(i), b"a-first").unwrap();
        }
        db.flush().unwrap();
        db.compact().unwrap();
        assert_eq!(non_empty(&db.shape()), [1], "fixture");
        db.close().expect("close");
    }

    // Every table the compaction worker creates waits for the gate. With a
    // 1-byte base, L1 is over its target at once: the worker claims
    // L1 → L2 and is held.
    let gate = Gate::new();
    {
        let gate = Arc::clone(&gate);
        hook.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_table(p)
                && thread::current().name() == Some("gluon-compact")
            {
                gate.pass();
            }
            Ok(())
        });
    }
    let db = Arc::new(
        Db::open(
            Arc::clone(&fs),
            dir(),
            Options {
                level_base_bytes: 1,
                ..opts
            },
        )
        .expect("reopen"),
    );
    let _open = OpenOnDrop(Arc::clone(&gate));
    assert!(
        gate.wait_waiters(1, LONG),
        "the background L1 → L2 compaction did not start"
    );

    // Three L0 tables, the stop trigger: the next write stalls, holding
    // the writer mutex, until a compaction shrinks L0.
    for n in 0..3u32 {
        db.put(&a(n), format!("a-l0-{n}").as_bytes()).unwrap();
        db.flush().unwrap();
    }
    assert_eq!(db.shape().tables.first().copied(), Some(3), "fixture");
    let writer = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.put(b"b-stalled", b"v"))
    };
    let compact_all = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.compact_all())
    };
    // Let `compact_all` reach the writer mutex (and, with the floor set
    // too early, set it) before the held compaction ends.
    thread::sleep(Duration::from_millis(300));
    assert!(
        !writer.is_finished(),
        "fixture: the write did not stall on L0's stop trigger"
    );
    gate.open();

    let (w, c) = within(
        "a writer stalled on L0 and compact_all (deadlock?)",
        BOUND,
        move || {
            (
                writer.join().expect("writer thread"),
                compact_all.join().expect("compact_all thread"),
            )
        },
    );
    w.expect("stalled write");
    c.expect("compact_all");
    assert_eq!(
        db.get(b"b-stalled").unwrap().as_deref(),
        Some(&b"v"[..]),
        "the stalled write"
    );
}
