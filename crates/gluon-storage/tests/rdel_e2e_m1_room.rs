//! Slice 049d, narrow re-review, M1 (added by the implementer): a refusal
//! for lack of room is retried only once the room is back, never on an
//! unchanged ledger (no busy loop), and the worker's pick re-evaluates it
//! on its own.
//!
//! The fixture is `rdel_e2e_review3`'s M1 case (the reviewer's latch
//! case): L1 holds 3,000,000 small keys, an iterator is positioned in
//! every L1 table, and range deletes fill L0 to its stop trigger, where
//! the L0 pick is refused for lack of the room the readers hold. Slice
//! 049e (§5.10) rewrote the deletes: identical ones under a snapshot (one
//! fragment of many sequences, which a streaming merge cannot split),
//! since 049d's disjoint deletes no longer refuse (ruling 1).
//!
//! - `room_short_*`: while the readers are held, every write returns
//!   `OverBudget` naming the shortage as transient, the pick is not run
//!   again (`MemoryUsage::carry_refusals` stays put: the worker sleeps,
//!   and `Manual`'s `run_background_once` finds nothing to do), and a
//!   write never blocks.
//! - Once the readers drop: `Manual`'s `run_background_once` runs the
//!   retried pick before any write asks for it (the pick re-evaluates the
//!   refusal itself); in `Threads` the next write asks the worker. Either
//!   way L0 drains and the write succeeds.
//!
//! Every body runs under a watchdog (a channel's `recv_timeout`, no
//! sleeps).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_m1_room`.

mod rdel_e2e_util;

use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use gluon_storage::db::{Background, IterOptions};
use gluon_storage::fs::SimFs;
use gluon_storage::{Error, Options, WriteBatch};

use rdel_e2e_util::open_ok;

const MIB: u64 = 1 << 20;
const L1_KEYS: u64 = 3_000_000;

/// Runs `f` on its own thread and fails if it takes longer than `limit`
/// (a blocked write is a hang) or panics.
fn watch(name: &str, limit: Duration, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(r);
    });
    match rx.recv_timeout(limit) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => panic!("{name}: {}", rdel_e2e_util::panic_text(&*e)),
        Err(RecvTimeoutError::Timeout) => panic!("{name}: blocked for {limit:?} (a hang)"),
        Err(RecvTimeoutError::Disconnected) => panic!("{name}: the thread vanished"),
    }
}

fn bkey(i: u64) -> Vec<u8> {
    format!("b{i:010}").into_bytes()
}

fn dkey(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("d{i:08}").into_bytes();
    k.push(c);
    k
}

/// `rdel_e2e_review3`'s M1 options.
fn opts(mode: Background) -> Options {
    let mut o = Options::default();
    o.background = mode;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 40;
    o.memtable_range_del_bytes = 256 << 10;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(10 * MIB);
    o.reserve_bytes = Some(0);
    o
}

fn case(mode: Background) {
    let name = format!("M1 room: no retry while short, a retry once back ({mode:?})");
    let ctx_name = name.clone();
    watch(&name, Duration::from_secs(90), move || {
        let ctx = ctx_name.as_str();
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &opts(mode), ctx));
        for c in 0..L1_KEYS / 1_000 {
            let mut b = WriteBatch::new();
            for i in c * 1_000..(c + 1) * 1_000 {
                b.put(&bkey(i), b"v");
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write {c}: {e}"));
            if c % 50 == 49 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            if c % 1_000 == 999 {
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
        }
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        for _ in 0..2 {
            for i in (0..L1_KEYS).step_by(53) {
                db.get(&bkey(i))
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            }
        }
        let mut its = Vec::new();
        for i in (0..L1_KEYS).step_by(2_000) {
            let mut it = db
                .iter(IterOptions::default())
                .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
            it.seek(&bkey(i))
                .unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
            its.push(it);
        }
        // Slice 049e (§5.10, ruling 1): under a streaming merge only a
        // single fragment whose list passes the room is refused, so the
        // deletes are identical (one fragment of many sequences), under a
        // snapshot (with none, GC keeps the list at one sequence). The
        // snapshot stays to the end.
        let _snap = db.snapshot();
        let mut b = WriteBatch::new();
        for _ in 0..1_000 {
            b.delete_range(&dkey(0, b'a'), Some(&dkey(0, b'b')));
        }
        let mut refused = None;
        for j in 0..400u64 {
            if let Err(e) = db.write(&b, false) {
                refused = Some(e);
                break;
            }
            // 30,000 sequences a memtable, below its 256 KiB list cap.
            if j % 30 == 29
                && let Err(e) = db.flush()
            {
                refused = Some(e);
                break;
            }
        }
        assert!(
            matches!(refused, Some(Error::OverBudget(_))),
            "{ctx}: fixture: a refusal while the readers are held: {refused:?}"
        );
        let refusals = db.memory_usage().carry_refusals;
        assert!(refusals >= 1, "{ctx}: fixture: the L0 pick was refused");

        // The room is still short: every write is refused at once, as a
        // transient shortage, and the pick is not run again.
        for k in 0..8 {
            let r = db.put(format!("held{k}").as_bytes(), b"v");
            let Err(Error::OverBudget(msg)) = &r else {
                panic!("{ctx}: write {k} while the readers are held: {r:?}");
            };
            assert!(
                msg.contains("transient"),
                "{ctx}: the refusal names its shortage as transient: {msg}"
            );
            if mode == Background::Manual {
                assert!(
                    !db.run_background_once()
                        .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}")),
                    "{ctx}: the pick ran again while the room is short"
                );
            }
            assert_eq!(
                db.memory_usage().carry_refusals,
                refusals,
                "{ctx}: write {k}: the pick was retried on an unchanged ledger"
            );
        }

        drop(its);
        if mode == Background::Manual {
            // The pick re-evaluates the refusal by itself.
            let mut steps = 0;
            while db
                .run_background_once()
                .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"))
            {
                steps += 1;
                assert!(steps < 64, "{ctx}: background steps do not end");
            }
            assert!(steps >= 1, "{ctx}: the refused pick was not retried");
            let l0 = db.shape().tables.first().copied().unwrap_or(0);
            assert!(l0 < 8, "{ctx}: L0 still at its stop trigger: {l0}");
        }
        db.put(b"after", b"v")
            .unwrap_or_else(|e| panic!("{ctx}: the write after the readers: {e}"));
        assert_eq!(
            db.get(b"after").unwrap().as_deref(),
            Some(&b"v"[..]),
            "{ctx}: the write after the readers"
        );
        assert_eq!(
            db.memory_usage().carry_refusals,
            refusals,
            "{ctx}: the retry was refused again"
        );
    });
}

#[test]
fn room_short_then_back_manual() {
    case(Background::Manual);
}

#[test]
fn room_short_then_back_threads() {
    case(Background::Threads);
}
