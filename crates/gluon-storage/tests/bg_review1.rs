//! Background steps on a caller's thread: a panic poisons the store, and concurrent steps never
//! flush one memtable twice.
//!
//! - A panic in a background step run on a caller's thread (`compact()` in `Threads`,
//!   `run_background_once` in any mode) must not leave the step's claim set: the store is poisoned,
//!   and later writes, flushes, compactions and steps return an error instead of waiting forever.
//! - Two threads running background steps at once never flush the same sealed memtable twice: the
//!   second flush would pop the next sealed memtable off the queue unflushed, and its WAL segments
//!   would later be deleted, losing its writes.

mod bg_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use bg_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Error};

const SHORT: Duration = Duration::from_secs(10);

/// Whether the calling thread is not one of the `Db`'s workers.
fn on_caller_thread() -> bool {
    !thread::current().name().unwrap_or("").starts_with("gluon-")
}

/// After a background step panicked: every mutating call returns an error
/// within the hang guard (none waits for the dead step's claim), and reads
/// still see `m`.
fn assert_poisoned_not_wedged(db: Arc<Db>, m: &Model, ctx: &str) {
    let d = Arc::clone(&db);
    let ctx2 = ctx.to_owned();
    within(&format!("{ctx}: calls after the panic"), SHORT, move || {
        let r = d.put(b"after", b"x");
        assert!(matches!(r, Err(Error::Poisoned)), "{ctx2}: put: {r:?}");
        assert!(d.flush().is_err(), "{ctx2}: flush");
        assert!(d.compact().is_err(), "{ctx2}: compact");
        assert!(d.run_background_once().is_err(), "{ctx2}: step");
        assert!(d.sync_wal().is_err(), "{ctx2}: sync_wal");
    });
    assert_db_eq(&db, m, &[b"after".to_vec()], ctx);
    let db = Arc::try_unwrap(db).expect("no other handle");
    let r = within(&format!("{ctx}: close"), SHORT, move || db.close());
    assert!(r.is_err(), "{ctx}: close after a panicked step: {r:?}");
}

/// `compact()` in `Threads` panics on the caller's thread at its first table read. The store is
/// poisoned, not wedged with its compaction claim held (which would make every later `compact()`
/// and every write at the L0 stop trigger wait forever).
#[test]
fn a_compaction_panicking_on_the_callers_thread_poisons_threads_mode() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        let mut o = base(Background::Threads);
        o.l0_compaction_trigger = 3;
        o.l0_stop_trigger = 3;
        o
    };
    let db = Arc::new(open(fs.clone(), opts).unwrap());
    let mut m = Model::new();
    db.put(b"a", b"1").unwrap();
    m.insert(b"a".to_vec(), b"1".to_vec());
    db.flush().unwrap();
    assert_eq!(l0(&db.shape()), 1);
    let armed = Arc::new(AtomicBool::new(true));
    {
        let armed = Arc::clone(&armed);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Read { .. })
                && is_table(ev.path())
                && on_caller_thread()
                && armed.swap(false, Ordering::SeqCst)
            {
                panic!("injected panic in a caller-thread compaction");
            }
            Ok(())
        });
    }
    let d = Arc::clone(&db);
    let r = within("compact() that panics", SHORT, move || {
        catch_unwind(AssertUnwindSafe(|| d.compact()))
    });
    assert!(r.is_err(), "compact() did not panic: {r:?}");
    assert!(!armed.load(Ordering::SeqCst), "the hook never fired");
    fs.clear_hook();
    assert_poisoned_not_wedged(db, &m, "Threads compact() panic");
}

/// L1 in `Manual`: `run_background_once` panics inside a flush step (at its
/// table sync) or inside a compaction step (at its first input read). Either
/// way the store is poisoned and nothing waits for the dead step's claim:
/// `flush()` and `compact()` in this mode run steps themselves and would
/// otherwise wait forever for the claim to clear.
#[test]
fn a_step_panicking_in_run_background_once_poisons_manual_mode() {
    for compaction in [false, true] {
        let ctx = if compaction {
            "Manual compaction step panic"
        } else {
            "Manual flush step panic"
        };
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
        let db = Arc::new(open(fs.clone(), opts).unwrap());
        let mut m = Model::new();
        let mut i = 0u32;
        let mut seal = |db: &Db, m: &mut Model| {
            let start = db.shape().imms;
            while db.shape().imms == start {
                assert!(i < 5000, "{ctx}: no memtable sealed");
                let k = format!("k{i:05}").into_bytes();
                let v = value(&format!("v{i}"), 100);
                db.put(&k, &v).unwrap();
                m.insert(k, v);
                i += 1;
            }
        };
        if compaction {
            for _ in 0..2 {
                seal(&db, &mut m);
                assert!(db.run_background_once().unwrap(), "{ctx}: flush step");
            }
            assert_eq!(l0(&db.shape()), 2, "{ctx}: {:?}", db.shape());
        } else {
            seal(&db, &mut m);
        }
        let armed = Arc::new(AtomicBool::new(true));
        {
            let armed = Arc::clone(&armed);
            fs.set_hook(move |ev| {
                let hit = if compaction {
                    matches!(ev, Ev::Read { path, .. } if is_table(path))
                } else {
                    matches!(ev, Ev::Sync(p) if is_table(p))
                };
                if hit && armed.swap(false, Ordering::SeqCst) {
                    panic!("injected panic in a background step");
                }
                Ok(())
            });
        }
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: the step"), SHORT, move || {
            catch_unwind(AssertUnwindSafe(|| d.run_background_once()))
        });
        assert!(r.is_err(), "{ctx}: the step did not panic: {r:?}");
        assert!(!armed.load(Ordering::SeqCst), "{ctx}: the hook never fired");
        fs.clear_hook();
        assert_poisoned_not_wedged(db, &m, ctx);
    }
}

/// `Manual` mode with three sealed memtables. Each round, thread A runs a step that is held at its
/// flush table's sync; while it is held, the test thread runs another step. Only one flush may run
/// at a time, so that step must not flush the same (oldest) memtable again. Then A finishes, the
/// rest is drained, and after a power loss every write (all of them synced) is recovered.
///
/// If the engine did not check the flush claim, the second step would flush the oldest memtable
/// too, then A's commit would pop the next memtable off the queue unflushed; the drain's next flush
/// would delete that memtable's WAL segments, and its writes would be gone after the crash.
#[test]
fn concurrent_steps_never_flush_one_sealed_memtable_twice() {
    for round in 0..4u32 {
        let ctx = format!("round {round}");
        let sim = SimFs::new();
        let fs = HookFs::over(&sim);
        let opts = {
            let mut o = base(Background::Manual);
            o.memtable_bytes = 4 << 10;
            o.max_imms = 8;
            o.l0_compaction_trigger = 100;
            o.l0_stop_trigger = 200;
            o
        };
        let db = Arc::new(open(fs.clone(), opts.clone()).unwrap());
        let mut m = Model::new();
        let mut i = 0u32;
        while db.shape().imms < 3 {
            assert!(i < 5000, "{ctx}: three memtables never sealed");
            let k = format!("r{round}-k{i:05}").into_bytes();
            let v = value(&format!("r{round}-v{i}"), 80 + (i % 7) as usize * 10);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
            i += 1;
        }
        db.put(b"tail", b"in the active memtable").unwrap();
        m.insert(b"tail".to_vec(), b"in the active memtable".to_vec());
        db.sync_wal().unwrap();

        // Hold the first flush to reach its table sync, and only that one.
        let gate = Gate::new();
        let _open = OpenOnDrop(Arc::clone(&gate));
        let first = Arc::new(AtomicBool::new(true));
        {
            let (gate, first) = (Arc::clone(&gate), Arc::clone(&first));
            fs.set_hook(move |ev| {
                if matches!(ev, Ev::Sync(p) if is_table(p)) && first.swap(false, Ordering::SeqCst) {
                    gate.pass();
                }
                Ok(())
            });
        }
        let a = {
            let db = Arc::clone(&db);
            thread::spawn(move || db.run_background_once())
        };
        assert!(
            gate.wait_waiters(1, SHORT),
            "{ctx}: the first flush never reached its table sync"
        );
        let d = Arc::clone(&db);
        let b = within(&format!("{ctx}: a second step"), SHORT, move || {
            d.run_background_once()
        });
        b.unwrap_or_else(|e| panic!("{ctx}: second step: {e}"));
        gate.open();
        let a = within(&format!("{ctx}: the held step"), SHORT, move || {
            a.join().expect("step thread panicked")
        });
        assert!(
            a.unwrap_or_else(|e| panic!("{ctx}: held step: {e}")),
            "{ctx}: the held step did no work"
        );
        fs.clear_hook();
        assert_db_eq(&db, &m, &[], &format!("{ctx}: after the race"));
        drain(&db, 100, &ctx);
        // Reads before the crash: the crash powers this file system off.
        assert_db_eq(&db, &m, &[], &format!("{ctx}: drained"));

        // Durability first: every write was synced, so a power loss now
        // must keep all of them.
        let img = sim.crash(
            CrashKind::PowerLoss,
            &mut SimRng::new(0x018_0012 + u64::from(round)),
        );
        let recovered = open(Arc::new(img), opts.clone()).unwrap();
        assert_db_eq(
            &recovered,
            &m,
            &[],
            &format!("{ctx}: recovered after a power loss"),
        );
        drop(recovered);

        let s = db.shape();
        assert_eq!(s.imms, 0, "{ctx}: sealed memtables left: {s:?}");
    }
}
