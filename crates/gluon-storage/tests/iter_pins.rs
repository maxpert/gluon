//! **Long-lived read pins**, held with `Db::pin_version` and with a `DbIter`,
//! in each of `Inline`, `Threads` and `Manual`.
//!
//! - **Self-deadlock gone** ([`self_deadlock_gone`]): a thread takes a
//!   holder, then writes until three memtable switches, two flushes and a
//!   compaction have run, then deletes every key the holder sees.
//! - **Deferral** ([`deferral`]): a compaction whose inputs a holder pins
//!   returns, its inputs stay; `Db::compact` returns while it lives; the
//!   drop and one background step, or `close`, delete them.
//! - **Order** ([`purge_order`]): each deferred input's `remove` after the
//!   synced manifest edit that drops it; oldest data first, one `sync_dir`
//!   right after each of the purge's removes.
//! - **No pin, no change** ([`no_pin_trace_is_unchanged`]): without a pin, the
//!   `Fs` op sequence of a fixed flush-and-compaction script equals a recorded
//!   trace (`iter_util/nopin_trace_*.txt`; re-record with
//!   `GLUON_ITER_RECORD_TRACE=1`).
//! - **Recovery**: deferred inputs at `Drop` without `close`, on a store
//!   poisoned while they are deferred, and across a manifest roll; the next
//!   open deletes them, the model holds.
//! - **Purge failure**: a failed `remove` or `sync_dir` in the purge
//!   poisons the store; the next open deletes the tables.
//! - **Memtables**: the flushed memtable's charge moves to the reader-held
//!   charge; the ledger returns to the twin store's without holders; a writer
//!   never waits on a held memtable.
//! - **Cap** and **charge**: `Db::iter` is `OverBudget` once the memtables
//!   that version pins hold reach the memtables share, changes nothing, and
//!   live iterators keep working; an iterator's buffers appear in `memory_usage()` and go on
//!   drop.
//! - **Edge cases**: a pin dropped between a compaction's two loads of the
//!   pin count ([`pin_dropped_between_the_loads`], at the hidden hook point
//!   `entry_cache::Point::CompactionPinsChecked`) still has its inputs
//!   deleted, with no step and no reopen; in `Threads` a holder's drop alone
//!   purges ([`threads_purge_on_drop`]), and returns while a flush or a
//!   compaction syncs the manifest ([`drop_during_an_install`]); a `next` whose sources' buffers
//!   grew, landing or exhausting, is charged within that `next`
//!   ([`hidden_growth`]).
//!
//! Not observable, so not tested here: "`tables_deleted` runs only after that
//! `sync_dir`" (in-memory; the crash sweep in `iter_crash` catches a lost
//! proof), and that the `Stall` count stays 0 (no public counter; a wait on a
//! held memtable shows as the hang in
//! `writer_never_waits_on_a_held_memtable`).
//!
//! Run: `cargo test -p gluon-storage --release --test iter_pins`.

mod bg_util;
mod iter_util;

use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Hook, Point};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::{DbIter, Error, IterOptions, WriteBatch};

use bg_util::{l0, wait_until};
use iter_util::named;
use iter_util::*;

/// One test per mode and holder kind.
macro_rules! per_mode_kind {
    ($name:ident, $f:expr) => {
        mod $name {
            use super::*;
            #[test]
            fn inline_version() {
                ($f)(Background::Inline, PinKind::Version)
            }
            #[test]
            fn inline_iter() {
                ($f)(Background::Inline, PinKind::Iter)
            }
            #[test]
            fn threads_version() {
                ($f)(Background::Threads, PinKind::Version)
            }
            #[test]
            fn threads_iter() {
                ($f)(Background::Threads, PinKind::Iter)
            }
            #[test]
            fn manual_version() {
                ($f)(Background::Manual, PinKind::Version)
            }
            #[test]
            fn manual_iter() {
                ($f)(Background::Manual, PinKind::Iter)
            }
        }
    };
}

/// One test per mode.
macro_rules! per_mode {
    ($name:ident, $f:expr) => {
        mod $name {
            use super::*;
            #[test]
            fn inline() {
                ($f)(Background::Inline)
            }
            #[test]
            fn threads() {
                ($f)(Background::Threads)
            }
            #[test]
            fn manual() {
                ($f)(Background::Manual)
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Self-deadlock

/// Memtable switches the self-deadlock script runs at least.
const SWITCHES: u64 = 16;

fn self_deadlock_gone(mode: Background, kind: PinKind) {
    let ctx = format!("self-deadlock ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let logs = Arc::new(AtomicU64::new(0));
        let tables = Arc::new(AtomicU64::new(0));
        let (l, t) = (Arc::clone(&logs), Arc::clone(&tables));
        let hook = bg_util::HookFs::over(&sim);
        hook.set_hook(move |ev| {
            if let bg_util::Ev::Create(p) = ev {
                if is_wal(p) {
                    l.fetch_add(1, Ordering::SeqCst);
                } else if number_of(p).is_some() {
                    t.fetch_add(1, Ordering::SeqCst);
                }
            }
            Ok(())
        });
        let mut o = pin_opts(mode);
        o.memtable_bytes = 64 << 10;
        let db = open_on(hook.clone(), &o, &ctx);
        let mut m0 = Model::new();
        for i in 0..100 {
            let k = format!("pre{i:04}").into_bytes();
            let v = value(&format!("pre{i}"), 200);
            db.put(&k, &v).unwrap();
            m0.insert(k, v);
        }
        db.flush().unwrap();
        assert_eq!(
            db.shape().tables.first(),
            Some(&1),
            "{ctx}: fixture: one L0 table"
        );
        let (logs0, tables0) = (logs.load(Ordering::SeqCst), tables.load(Ordering::SeqCst));
        let mut holder = hold(&db, kind, &ctx);
        let mut later = Model::new();
        let mut i = 0u32;
        loop {
            relieve(&db, mode, &ctx);
            let k = format!("w{i:06}").into_bytes();
            let v = value(&format!("w{i}"), 200);
            db.put(&k, &v)
                .unwrap_or_else(|e| panic!("{ctx}: put {i}: {e}"));
            later.insert(k, v);
            i += 1;
            let s = db.shape();
            let switches = logs.load(Ordering::SeqCst) - logs0;
            let built = tables.load(Ordering::SeqCst) - tables0;
            // At least three switches, two flushes and a compaction; and more
            // switches than `l0_stop_trigger`, so that in `Threads` a
            // compaction worker blocked by the holder would stall this writer
            // on L0.
            if switches >= SWITCHES && built >= 3 && s.tables.get(1).is_some_and(|&n| n > 0) {
                break;
            }
            assert!(
                i < 20_000,
                "{ctx}: no three switches, two flushes and a compaction after {i} puts \
                 ({switches} switches, {built} tables built, shape {s:?})"
            );
        }
        // Delete every key the holder sees, while it lives.
        match holder.iter() {
            Some(it) => {
                let mut seen = Pairs::new();
                it.seek_to_first().unwrap();
                while it.valid() {
                    let (k, v) = (it.key().unwrap().to_vec(), it.value().unwrap().to_vec());
                    relieve(&db, mode, &ctx);
                    db.delete(&k)
                        .unwrap_or_else(|e| panic!("{ctx}: delete {}: {e}", show(&k)));
                    seen.push((k, v));
                    it.next().unwrap();
                }
                assert_pairs(
                    &seen,
                    &pairs(&m0),
                    &format!("{ctx}: the iterator's results"),
                );
            }
            None => {
                for k in m0.keys() {
                    relieve(&db, mode, &ctx);
                    db.delete(k).unwrap();
                }
            }
        }
        drop(holder);
        relieve(&db, mode, &ctx);
        let u = db.memory_usage();
        assert!(u.memtables.live <= u.memtables.limit, "{ctx}: {u:?}");
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(
            &got,
            &pairs(&later),
            &format!("{ctx}: data after the deletes"),
        );
        db.close().unwrap();
    })
}

per_mode_kind!(self_deadlock, self_deadlock_gone);

// ---------------------------------------------------------------------------
// Deferral

#[derive(Debug, Clone, Copy)]
enum End {
    Step,
    Close,
}

fn deferral(mode: Background, kind: PinKind, end: End) {
    let ctx = format!("deferral ({mode:?}, {kind:?}, {end:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let o = pin_opts(mode);
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        assert_on_disk(
            &sim,
            &inputs,
            &format!("{ctx}: after the compaction returned"),
        );
        db.compact()
            .unwrap_or_else(|e| panic!("{ctx}: Db::compact while pinned: {e}"));
        assert_on_disk(&sim, &inputs, &format!("{ctx}: after Db::compact"));
        // Later compactions, of tables no holder pins, still run.
        round(&db, &mut m, 2, &ctx);
        round(&db, &mut m, 3, &ctx);
        db.compact().unwrap();
        assert_on_disk(&sim, &inputs, &format!("{ctx}: after later compactions"));
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data while pinned"));
        drop(holder);
        match end {
            End::Step => {
                db.run_background_once()
                    .unwrap_or_else(|e| panic!("{ctx}: step after the drop: {e}"));
                let set: BTreeSet<u64> = inputs.iter().copied().collect();
                assert!(
                    wait_until(HANG, || table_numbers(&sim).is_disjoint(&set)),
                    "{ctx}: the inputs are still on disk after the drop and a step"
                );
                assert_gone(&sim, &inputs, &ctx);
                db.close().unwrap();
            }
            End::Close => {
                db.close()
                    .unwrap_or_else(|e| panic!("{ctx}: close after the drop: {e}"));
                assert_gone(&sim, &inputs, &format!("{ctx}: after close"));
            }
        }
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[], &ctx);
    })
}

per_mode_kind!(deferral_then_step, |m, k| deferral(m, k, End::Step));
per_mode_kind!(deferral_then_close, |m, k| deferral(m, k, End::Close));
per_mode_kind!(
    purge_keeps_held_inputs,
    named::purge_keeps_inputs_a_live_holder_pins
);

// ---------------------------------------------------------------------------
// Order

fn purge_order(mode: Background, kind: PinKind) {
    let ctx = format!("purge order ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let (hook, log) = logged(&sim, |_| Ok(()));
        let o = pin_opts(mode);
        let db = open_on(hook.clone(), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        drop(holder);
        db.run_background_once().unwrap();
        let set: BTreeSet<u64> = inputs.iter().copied().collect();
        assert!(
            wait_until(HANG, || table_numbers(&sim).is_disjoint(&set)),
            "{ctx}: inputs never deleted"
        );
        db.close().unwrap();
        let ops = snapshot_log(&log);
        let top = *inputs.iter().max().unwrap();
        let out = ops
            .iter()
            .position(|op| matches!(op, Op::Create(p) if number_of(p).is_some_and(|n| n > top)))
            .unwrap_or_else(|| panic!("{ctx}: no compaction output created"));
        let mut removes = Vec::new();
        for &n in &inputs {
            let at: Vec<usize> = ops
                .iter()
                .enumerate()
                .filter(|(_, op)| matches!(op, Op::Remove(p) if number_of(p) == Some(n)))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(
                at.len(),
                1,
                "{ctx}: input {n:016x} removed {} times",
                at.len()
            );
            let rm = at[0];
            // The edit that drops it: a manifest append after the output
            // exists, then a manifest sync, both before the remove.
            let append = (out..rm)
                .find(|&i| matches!(&ops[i], Op::Append(p, _) if is_manifest(p)))
                .unwrap_or_else(|| {
                    panic!("{ctx}: input {n:016x} removed before any manifest edit")
                });
            assert!(
                (append..rm).any(|i| matches!(&ops[i], Op::Sync(p) if is_manifest(p))),
                "{ctx}: input {n:016x} removed before the manifest edit that drops it was \
                 synced"
            );
            removes.push(rm);
        }
        // Oldest data first (round 0's table, then round 1's), a `sync_dir`
        // after each, and nothing else in between.
        assert!(
            removes.windows(2).all(|w| w[0] < w[1]),
            "{ctx}: inputs {inputs:x?} removed at {removes:?}, not oldest first"
        );
        let dir = Path::new(DIR);
        let last = *removes.last().unwrap();
        for (i, op) in ops.iter().enumerate().take(last + 2).skip(removes[0]) {
            assert!(
                removes.contains(&i) != matches!(op, Op::SyncDir(p) if p == dir),
                "{ctx}: the purge's removes are interleaved with {op:?}"
            );
            assert!(
                !removes.contains(&i) || matches!(ops.get(i + 1), Some(Op::SyncDir(p)) if p == dir),
                "{ctx}: no sync_dir after {op:?}"
            );
        }
        assert!(
            !matches!(ops.get(last + 2), Some(Op::SyncDir(p)) if p == dir),
            "{ctx}: more than one sync_dir after the purge's last remove"
        );
    })
}

per_mode_kind!(order, purge_order);

// ---------------------------------------------------------------------------
// No pin, no change

fn trace_path(mode: Background) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/iter_util")
        .join(format!(
            "nopin_trace_{}.txt",
            format!("{mode:?}").to_lowercase()
        ))
}

fn no_pin_trace_is_unchanged(mode: Background) {
    let sim = SimFs::new();
    let (hook, log) = logged(&sim, |_| Ok(()));
    let o = pin_opts(mode);
    let db = open_on(hook.clone(), &o, "trace");
    log.lock().unwrap().clear();
    let mut m = Model::new();
    for r in 0..4 {
        round(&db, &mut m, r, "trace");
        if mode == Background::Manual {
            drain(&db, "trace");
        }
    }
    db.compact_all().unwrap();
    db.close().unwrap();
    let got: Vec<String> = snapshot_log(&log).iter().map(Op::line).collect();
    let path = trace_path(mode);
    if std::env::var("GLUON_ITER_RECORD_TRACE").is_ok_and(|v| v == "1") {
        std::fs::write(&path, got.join("\n") + "\n").expect("write the trace");
        eprintln!("recorded {} ops to {}", got.len(), path.display());
        return;
    }
    let want =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let want: Vec<&str> = want.lines().collect();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            g, w,
            "{mode:?}: with no pin ever live, Fs op {i} differs from the trace recorded on main"
        );
    }
    assert_eq!(
        got.len(),
        want.len(),
        "{mode:?}: with no pin ever live, the op count differs from the trace recorded on main"
    );
}

#[test]
fn no_pin_trace_is_unchanged_inline() {
    no_pin_trace_is_unchanged(Background::Inline);
}

#[test]
fn no_pin_trace_is_unchanged_manual() {
    no_pin_trace_is_unchanged(Background::Manual);
}

// ---------------------------------------------------------------------------
// Recovery

fn drop_without_close(mode: Background, kind: PinKind) {
    let ctx = format!("drop without close ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let o = pin_opts(mode);
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        match holder {
            Holder::Version(pin) => {
                drop(db);
                assert_on_disk(&sim, &inputs, &format!("{ctx}: after Drop"));
                drop(pin);
            }
            Holder::Iter(it) => {
                drop(it);
                drop(db);
                if mode != Background::Threads {
                    // Dropping the iterator does no I/O, and Drop of the `Db`
                    // runs no purge.
                    assert_on_disk(&sim, &inputs, &format!("{ctx}: after Drop"));
                }
            }
        }
        let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(7));
        reopen_holds(Arc::new(img), &o, &m, &inputs, &[], &ctx);
    })
}

per_mode_kind!(recovery_drop_without_close, drop_without_close);

fn poisoned_while_deferred(mode: Background, kind: PinKind) {
    let ctx = format!("poisoned while deferred ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let o = pin_opts(mode);
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        sim.fail_next(SimOp::Sync, is_wal, io::ErrorKind::Other, 1);
        let mut b = WriteBatch::new();
        b.put(b"zz", b"poison");
        assert!(
            db.write(&b, true).is_err(),
            "{ctx}: fixture: the WAL sync failed"
        );
        assert!(
            matches!(db.put(b"zz", b"x"), Err(Error::Poisoned)),
            "{ctx}: poisoned"
        );
        drop(holder);
        assert!(
            db.run_background_once().is_err(),
            "{ctx}: a step on a poisoned store"
        );
        assert!(db.close().is_err(), "{ctx}: close of a poisoned store");
        assert_on_disk(
            &sim,
            &inputs,
            &format!("{ctx}: a poisoned store's purge deletes nothing"),
        );
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[b"zz"], &ctx);
    })
}

per_mode_kind!(recovery_poisoned, poisoned_while_deferred);

fn roll_while_deferred(mode: Background, kind: PinKind) {
    let ctx = format!("manifest roll while deferred ({mode:?}, {kind:?})");
    within_for(&ctx.clone(), 3 * HANG, move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.max_manifest_bytes = 64 << 10;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        let before = manifests(&sim);
        let mut r = 0u32;
        while manifests(&sim) == before {
            // A 1,000-byte key: each flush's edit is about 2 KB.
            let mut k = vec![b'k'; 1000];
            k[996..].copy_from_slice(&r.to_be_bytes());
            let v = value(&format!("big{r}"), 50);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
            db.flush()
                .unwrap_or_else(|e| panic!("{ctx}: flush {r}: {e}"));
            relieve(&db, mode, &ctx);
            r += 1;
            assert!(r < 400, "{ctx}: no manifest roll in 400 flushes");
        }
        assert_on_disk(&sim, &inputs, &format!("{ctx}: after the roll"));
        match holder {
            Holder::Version(pin) => {
                drop(db);
                drop(pin);
                assert_on_disk(&sim, &inputs, &format!("{ctx}: after Drop"));
            }
            Holder::Iter(it) => {
                drop(it);
                drop(db);
                if mode != Background::Threads {
                    assert_on_disk(&sim, &inputs, &format!("{ctx}: after Drop"));
                }
            }
        }
        let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(11));
        reopen_holds(Arc::new(img), &o, &m, &inputs, &[], &ctx);
    })
}

per_mode_kind!(recovery_manifest_roll, roll_while_deferred);

// ---------------------------------------------------------------------------
// Purge failure

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fail {
    Remove,
    SyncDir,
}

fn purge_failure(mode: Background, kind: PinKind, fail: Fail) {
    let ctx = format!("purge failure ({mode:?}, {kind:?}, {fail:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let armed = Arc::new(AtomicBool::new(false));
        let fired: Arc<Mutex<Vec<Op>>> = Arc::default();
        let (a, f) = (Arc::clone(&armed), Arc::clone(&fired));
        let (hook, _log) = logged(&sim, move |op| {
            if !a.load(Ordering::SeqCst) {
                return Ok(());
            }
            let hit = match (fail, op) {
                (Fail::Remove, Op::Remove(p)) => number_of(p).is_some(),
                (Fail::SyncDir, Op::SyncDir(p)) => p == Path::new(DIR),
                _ => false,
            };
            if hit {
                a.store(false, Ordering::SeqCst);
                f.lock().unwrap().push(op.clone());
                return Err(io::Error::other("injected purge failure"));
            }
            Ok(())
        });
        let o = pin_opts(mode);
        let db = open_on(hook.clone(), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        armed.store(true, Ordering::SeqCst);
        drop(holder);
        // `Inline` and `Manual`: this step runs the purge, which fails.
        // `Threads`: the worker purges when the holder drops; a step then
        // fails once the store is poisoned.
        assert!(
            wait_until(HANG, || db.run_background_once().is_err()),
            "{ctx}: no step fails after a failed purge (the store is not poisoned)"
        );
        assert_eq!(
            fired.lock().unwrap().len(),
            1,
            "{ctx}: the fault never fired: no purge ran"
        );
        assert!(
            matches!(db.put(b"after", b"x"), Err(Error::Poisoned)),
            "{ctx}: a failed purge must poison the store"
        );
        if let Some(Op::Remove(p)) = fired.lock().unwrap().first() {
            assert!(
                sim.exists(p),
                "{ctx}: the table whose remove failed is gone"
            );
        }
        assert!(db.close().is_err(), "{ctx}: close of a poisoned store");
        let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(13));
        reopen_holds(Arc::new(img), &o, &m, &inputs, &[], &ctx);
    })
}

per_mode_kind!(purge_remove_failure, |m, k| purge_failure(
    m,
    k,
    Fail::Remove
));
per_mode_kind!(purge_sync_dir_failure, |m, k| purge_failure(
    m,
    k,
    Fail::SyncDir
));

// ---------------------------------------------------------------------------
// Memtables

per_mode_kind!(
    memtable_charge_moves,
    named::flush_moves_the_held_memtable_charge
);
per_mode_kind!(
    writer_never_waits,
    named::writer_never_waits_on_a_held_memtable
);

/// The ledger after three memtable generations, each pinned by an
/// iterator that then drops, equals the twin store's that took none
/// (`Inline` and `Manual`: deterministic; `Threads` is covered by
/// `memtable_charge_moves`).
fn ledger_returns_to_baseline(mode: Background) {
    let run = |iters: bool| {
        let ctx = format!("ledger twin ({mode:?}, iterators {iters})");
        within(&ctx.clone(), move || {
            let sim = SimFs::new();
            let mut o = pin_opts(mode);
            o.l0_compaction_trigger = 64;
            o.l0_stop_trigger = 64;
            let db = open_on(Arc::new(sim.clone()), &o, &ctx);
            let mut held: Vec<DbIter<'_>> = Vec::new();
            for g in 0..3 {
                if iters {
                    let mut it = db.iter(IterOptions::default()).unwrap();
                    it.seek_to_first().unwrap();
                    held.push(it);
                }
                for i in 0..100 {
                    let k = format!("g{g}-{i:04}").into_bytes();
                    db.put(&k, &value(&k.escape_ascii().to_string(), 300))
                        .unwrap();
                }
                db.flush().unwrap();
            }
            let mid = db.memory_usage();
            drop(held);
            let u = db.memory_usage();
            db.close().unwrap();
            (mid, u)
        })
    };
    let (_, plain) = run(false);
    let (mid, after) = run(true);
    assert_eq!(
        after.memtables.live, plain.memtables.live,
        "{mode:?}: memtables"
    );
    assert_eq!(
        after.metadata.live, plain.metadata.live,
        "{mode:?}: the ledger did not return to the twin's once every iterator dropped \
         (while held: {mid:?}; twin: {plain:?})"
    );
    assert!(
        mid.memtables.live <= plain.memtables.live,
        "{mode:?}: held memtables still count in the memtables share: {mid:?}"
    );
}

#[test]
fn ledger_returns_to_baseline_inline() {
    ledger_returns_to_baseline(Background::Inline);
}

#[test]
fn ledger_returns_to_baseline_manual() {
    ledger_returns_to_baseline(Background::Manual);
}

// ---------------------------------------------------------------------------
// Cap

fn cap(mode: Background) {
    let ctx = format!("cap ({mode:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        for i in 0..10 {
            let k = format!("pre{i}").into_bytes();
            db.put(&k, b"p").unwrap();
            m.insert(k, b"p".to_vec());
        }
        db.flush().unwrap();
        let mut iters: Vec<(DbIter<'_>, Model)> = Vec::new();
        let mut pins = Vec::new();
        let mut refused = None;
        for g in 0..12u32 {
            let before = db.memory_usage();
            match db.iter(IterOptions::default()) {
                Ok(it) => iters.push((it, m.clone())),
                Err(Error::OverBudget(msg)) => {
                    assert_eq!(
                        db.memory_usage(),
                        before,
                        "{ctx}: a refused Db::iter changed memory_usage ({msg})"
                    );
                    refused = Some(g);
                    break;
                }
                Err(e) => panic!("{ctx}: generation {g}: Db::iter: {e}"),
            }
            // About 840 KB of memtable, which the pin just taken holds.
            pins.push(db.pin_version());
            for i in 0..200 {
                let k = format!("g{g:02}-{i:04}").into_bytes();
                let v = value(&format!("g{g}-{i}"), 4096);
                db.put(&k, &v).unwrap();
                m.insert(k, v);
            }
            db.flush().unwrap();
        }
        let g = refused.unwrap_or_else(|| {
            panic!(
                "{ctx}: Db::iter never refused, with 12 pins each holding a flushed \
                 memtable ({:?})",
                db.memory_usage()
            )
        });
        assert!(
            g >= 3,
            "{ctx}: refused at generation {g}, below the memtables share ({:?})",
            db.memory_usage()
        );
        for (n, (it, want)) in iters.iter_mut().enumerate() {
            let got = walk_all(it)
                .unwrap_or_else(|e| panic!("{ctx}: live iterator {n} while over the cap: {e}"));
            assert_pairs(&got, &pairs(want), &format!("{ctx}: live iterator {n}"));
        }
        drop(pins.pop().unwrap());
        let mut it = db
            .iter(IterOptions::default())
            .unwrap_or_else(|e| panic!("{ctx}: Db::iter after dropping one pin: {e}"));
        let got = walk_all(&mut it).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: the new iterator"));
        drop(it);
        drop(iters);
        drop(pins);
        db.close().unwrap();
    })
}

per_mode!(cap_at_the_memtables_share, cap);

// ---------------------------------------------------------------------------
// Charge

fn charge(mode: Background) {
    let ctx = format!("iterator charge ({mode:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.l0_compaction_trigger = 64;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        for i in 0..19 {
            db.put(format!("a{i:02}").as_bytes(), b"small").unwrap();
        }
        // A value above 4 KiB is the last of its frame. So the big one has a frame of its
        // own, and the step into that reads all of it.
        db.put(b"a19", &value("ends a frame", 5_000)).unwrap();
        db.put(b"m-big", &value("big", 64 << 10)).unwrap();
        for i in 0..20 {
            db.put(format!("z{i:02}").as_bytes(), b"small").unwrap();
        }
        db.flush().unwrap();
        db.check_table_cache().unwrap();
        let md0 = db.memory_usage().metadata.live;
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek_to_first().unwrap();
        while it.key().is_some_and(|k| k <= &b"m-big"[..]) {
            it.next().unwrap();
        }
        assert_eq!(
            it.key(),
            Some(&b"z00"[..]),
            "{ctx}: walked past the big value"
        );
        let md1 = db.memory_usage().metadata.live;
        eprintln!(
            "{ctx}: charge after passing a 64 KiB value: {} B",
            md1.saturating_sub(md0)
        );
        assert!(
            md1 >= md0 + (64 << 10),
            "{ctx}: an iterator that passed a 64 KiB value charges {} B",
            md1.saturating_sub(md0)
        );
        drop(it);
        assert_eq!(
            db.memory_usage().metadata.live,
            md0,
            "{ctx}: the iterator's charge outlives it"
        );
        db.close().unwrap();
    })
}

per_mode!(charge_of_an_iterator, charge);

// ---------------------------------------------------------------------------
// Edge cases of deferral and of the iterator's charge

/// The last long-lived pin is dropped after the compaction found its inputs
/// pinned (its wait skipped) and before it decides whether to defer them. The
/// inputs must still go, by the compaction's own purge, with no later step
/// and no reopen: deferred, never leaked until the next open.
///
/// The drop happens at the hidden hook point `CompactionPinsChecked`
/// (`entry_cache::Point`, reached only with the entry cache on), on the
/// thread running the compaction: the hook takes the `VersionPin` out of
/// its slot and drops it there, and records the store's tables at that
/// moment (the inputs are still on disk then).
fn pin_dropped_between_the_loads(mode: Background) {
    let ctx = format!("pin dropped between the compaction's loads ({mode:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        // The entry cache on (its 4 MiB minimum): the hook needs it.
        o.block_cache_bytes = 16 << 20;
        o.entry_cache_share = 25;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        round(&db, &mut m, 0, &ctx);
        let first = table_numbers(&sim);
        assert_eq!(first.len(), 1, "{ctx}: fixture: one L0 table after round 0");
        let slot = Arc::new(Mutex::new(Some(db.pin_version())));
        let at_hook: Arc<Mutex<Option<BTreeSet<u64>>>> = Arc::new(Mutex::new(None));
        let fired = Arc::new(AtomicU64::new(0));
        let hook: Hook = {
            let (slot, at_hook, fired, sim) = (
                Arc::clone(&slot),
                Arc::clone(&at_hook),
                Arc::clone(&fired),
                sim.clone(),
            );
            Arc::new(move |p: Point| {
                if p != Point::CompactionPinsChecked {
                    return;
                }
                fired.fetch_add(1, Ordering::SeqCst);
                let pin = slot.lock().unwrap().take();
                if pin.is_some() {
                    *at_hook.lock().unwrap() = Some(table_numbers(&sim));
                }
                drop(pin);
            })
        };
        db.set_entry_cache_hook(Some(hook));
        round(&db, &mut m, 1, &ctx);
        assert!(
            wait_until(HANG / 2, || at_hook.lock().unwrap().is_some()),
            "{ctx}: fixture: the compaction never reached the hook with the pin live \
             (fired {} times)",
            fired.load(Ordering::SeqCst)
        );
        // The inputs: round 0's table and round 1's flush output, the
        // lowest new number on disk at the hook (see `deferred`).
        let seen = at_hook.lock().unwrap().clone().unwrap();
        let flushed = seen
            .difference(&first)
            .next()
            .copied()
            .unwrap_or_else(|| panic!("{ctx}: fixture: round 1 flushed no table"));
        let inputs: Vec<u64> = first.iter().copied().chain([flushed]).collect();
        assert!(
            wait_until(HANG / 2, || l0(&db.shape()) == 0),
            "{ctx}: fixture: the compaction never installed its edit"
        );
        let set: BTreeSet<u64> = inputs.iter().copied().collect();
        assert!(
            wait_until(HANG / 2, || table_numbers(&sim).is_disjoint(&set)),
            "{ctx}: inputs {inputs:?} still on disk after the compaction returned, with no \
             pin live (tables now {:?}): neither deleted nor deferred",
            table_numbers(&sim)
        );
        assert_gone(&sim, &inputs, &ctx);
        db.set_entry_cache_hook(None);
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data"));
        db.close().unwrap();
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[], &ctx);
    })
}

per_mode!(
    pin_dropped_between_compaction_loads,
    pin_dropped_between_the_loads
);

/// A call in progress that holds an input of a compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Passing {
    /// A `get`, stopped after it loaded the version.
    Get,
    /// The flush that wrote the input, stopped in its last step (the removal
    /// of the WAL segment): `Db::flush` returned when its table was installed,
    /// and the compaction can run meanwhile.
    Flush,
}

/// `Threads`: a compaction of two tables, both held by a long-lived pin, and
/// one or both by `by`, a call in progress that outlasts it. The pin drops at
/// `CompactionPinsChecked`, so the compaction defers its inputs, and its own
/// purge finds one still held. They must go once the call ends, with no later
/// flush, compaction, background step or `close`.
///
/// With `again`, a new pin is taken before the call ends. The worker must then
/// not wait for the call: it compacts two more tables. The inputs of both
/// compactions go once the call and the pin are gone.
fn deferred_inputs_go_when_a_call_ends(by: Passing, again: bool) {
    let ctx = format!("deferred inputs held by a call in progress ({by:?}, again {again})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let gate = bg_util::Gate::new();
        let hook_fs = bg_util::HookFs::over(&sim);
        let removes = Arc::new(AtomicU64::new(0));
        {
            let (gate, removes) = (Arc::clone(&gate), Arc::clone(&removes));
            hook_fs.set_hook(move |ev| {
                // Each flush removes one segment: the second is round 1's.
                if let bg_util::Ev::Remove(p) = ev
                    && is_wal(p)
                    && removes.fetch_add(1, Ordering::SeqCst) == 1
                    && by == Passing::Flush
                {
                    gate.pass();
                }
                Ok(())
            });
        }
        let mut o = pin_opts(Background::Threads);
        // The entry cache on: the hook needs it.
        o.block_cache_bytes = 16 << 20;
        o.entry_cache_share = 25;
        let db = Arc::new(open_on(hook_fs.clone(), &o, &ctx));
        let _open = bg_util::OpenOnDrop(Arc::clone(&gate));
        let mut m = Model::new();
        round(&db, &mut m, 0, &ctx);
        let first = table_numbers(&sim);
        assert_eq!(first.len(), 1, "{ctx}: fixture: one L0 table after round 0");

        let slot = Arc::new(Mutex::new(Some(db.pin_version())));
        let at_hook: Arc<Mutex<Option<BTreeSet<u64>>>> = Arc::new(Mutex::new(None));
        let hook: Hook = {
            let (slot, at_hook) = (Arc::clone(&slot), Arc::clone(&at_hook));
            let (gate, sim) = (Arc::clone(&gate), sim.clone());
            Arc::new(move |p: Point| match p {
                Point::GetSeqLoaded if std::thread::current().name() == Some("passing get") => {
                    gate.pass();
                }
                Point::CompactionPinsChecked => {
                    let pin = slot.lock().unwrap().take();
                    if pin.is_some() {
                        *at_hook.lock().unwrap() = Some(table_numbers(&sim));
                    }
                    drop(pin);
                }
                _ => {}
            })
        };
        db.set_entry_cache_hook(Some(hook));
        let get = (by == Passing::Get).then(|| {
            let db = Arc::clone(&db);
            let get = std::thread::Builder::new().name("passing get".into());
            let get = get.spawn(move || db.get(b"key0000").unwrap()).unwrap();
            assert!(gate.wait_waiters(1, HANG / 2), "fixture: no get held");
            get
        });
        round(&db, &mut m, 1, &ctx);
        assert!(
            wait_until(HANG / 2, || at_hook.lock().unwrap().is_some()),
            "{ctx}: fixture: the compaction never reached the hook with the pin live"
        );
        // Returns once no compaction runs: this one has deferred and purged.
        db.compact().unwrap();
        assert!(gate.wait_waiters(1, HANG / 2), "{ctx}: fixture: no {by:?}");
        let seen = at_hook.lock().unwrap().clone().unwrap();
        let flushed = *seen.difference(&first).next().expect("round 1's table");
        let mut inputs: Vec<u64> = first.iter().copied().chain([flushed]).collect();
        assert_on_disk(&sim, &inputs, &format!("{ctx}: while held"));

        if again {
            let pin = db.pin_version();
            let before = table_numbers(&sim);
            round(&db, &mut m, 2, &ctx);
            round(&db, &mut m, 3, &ctx);
            // By the worker: nothing here runs a compaction.
            assert!(
                wait_until(HANG / 2, || l0(&db.shape()) == 0),
                "{ctx}: the worker still waits for the call with a pin live"
            );
            assert_on_disk(&sim, &inputs, &format!("{ctx}: with the new pin"));
            // The first compaction's output, an input of the second.
            inputs.push(*before.iter().max().unwrap());
            drop(pin);
        }
        gate.open();
        let set: BTreeSet<u64> = inputs.iter().copied().collect();
        assert!(
            wait_until(HANG / 2, || table_numbers(&sim).is_disjoint(&set)),
            "{ctx}: inputs {inputs:?} still on disk after the call ended, with no pin live \
             (tables now {:?})",
            table_numbers(&sim)
        );
        if let Some(get) = get {
            assert!(get.join().unwrap().is_some(), "{ctx}: the held get");
        }
        db.set_entry_cache_hook(None);
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data"));
        Arc::into_inner(db).expect("sole owner").close().unwrap();
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[], &ctx);
    })
}

#[test]
fn deferred_inputs_go_when_a_get_ends() {
    deferred_inputs_go_when_a_call_ends(Passing::Get, false);
}

#[test]
fn deferred_inputs_go_when_their_flush_ends() {
    deferred_inputs_go_when_a_call_ends(Passing::Flush, false);
}

#[test]
fn a_new_pin_ends_the_wait_for_a_call() {
    deferred_inputs_go_when_a_call_ends(Passing::Get, true);
}

/// A step whose install is stopped in the sync of the manifest, on the worker
/// that runs it, with the state lock held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parked {
    Flush,
    Compaction,
}

/// `Threads`: an iterator that holds up a deletion drops while a flush or a
/// compaction is stopped in the sync of its manifest edit. The drop returns
/// while the sync is still stopped: it does not wait for the step's I/O.
///
/// Nor is its request to purge lost. A get holds one of the deferred inputs
/// until the stopped step is over, so that step's own purge leaves them. They
/// go once the get ends, with no later step.
fn drop_during_an_install(step: Parked) {
    let ctx = format!("an iterator dropped during the install of a {step:?}");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let (sync, call) = (bg_util::Gate::new(), bg_util::Gate::new());
        let armed = Arc::new(AtomicBool::new(false));
        let hook_fs = bg_util::HookFs::over(&sim);
        {
            let (sync, armed) = (Arc::clone(&sync), Arc::clone(&armed));
            let worker = match step {
                Parked::Flush => "gluon-flush",
                Parked::Compaction => "gluon-compact",
            };
            hook_fs.set_hook(move |ev| {
                if let bg_util::Ev::Sync(p) = ev
                    && bg_util::is_manifest(p)
                    && armed.load(Ordering::SeqCst)
                    && std::thread::current().name() == Some(worker)
                {
                    sync.pass();
                }
                Ok(())
            });
        }
        let mut o = pin_opts(Background::Threads);
        // The entry cache on: the hook needs it.
        o.block_cache_bytes = 16 << 20;
        o.entry_cache_share = 25;
        let db = Arc::new(open_on(hook_fs.clone(), &o, &ctx));
        let _sync = bg_util::OpenOnDrop(Arc::clone(&sync));
        let _call = bg_util::OpenOnDrop(Arc::clone(&call));
        let mut m = Model::new();
        round(&db, &mut m, 0, &ctx);
        let first = table_numbers(&sim);
        assert_eq!(first.len(), 1, "{ctx}: fixture: one L0 table after round 0");

        // The iterator, on a thread of its own.
        let (drop_it, told) = mpsc::channel::<()>();
        let (tell, dropper) = mpsc::channel::<&str>();
        let iter = {
            let db = Arc::clone(&db);
            std::thread::spawn(move || {
                let mut it = db.iter(IterOptions::default()).unwrap();
                it.seek_to_first().unwrap();
                tell.send("open").unwrap();
                let _ = told.recv();
                drop(it);
                let _ = tell.send("dropped");
            })
        };
        assert_eq!(dropper.recv_timeout(HANG / 2), Ok("open"), "{ctx}: fixture");
        let hook: Hook = {
            let call = Arc::clone(&call);
            Arc::new(move |p: Point| {
                if matches!(p, Point::GetSeqLoaded)
                    && std::thread::current().name() == Some("passing get")
                {
                    call.pass();
                }
            })
        };
        db.set_entry_cache_hook(Some(hook));
        let get = {
            let db = Arc::clone(&db);
            let get = std::thread::Builder::new().name("passing get".into());
            get.spawn(move || db.get(b"key0000").unwrap()).unwrap()
        };
        assert!(
            call.wait_waiters(1, HANG / 2),
            "{ctx}: fixture: no get held"
        );

        round(&db, &mut m, 1, &ctx);
        assert!(
            wait_until(HANG / 2, || l0(&db.shape()) == 0),
            "{ctx}: fixture: no compaction of rounds 0 and 1"
        );
        // Returns once no compaction runs: this one has deferred its inputs.
        db.compact().unwrap();
        let flushed = *table_numbers(&sim)
            .difference(&first)
            .next()
            .expect("round 1's table");
        let inputs: Vec<u64> = first.iter().copied().chain([flushed]).collect();
        assert_on_disk(&sim, &inputs, &format!("{ctx}: while held"));

        // One more round is a flush, two are a compaction too.
        armed.store(true, Ordering::SeqCst);
        let writer = {
            let (db, ctx) = (Arc::clone(&db), ctx.clone());
            std::thread::spawn(move || {
                round(&db, &mut m, 2, &ctx);
                if step == Parked::Compaction {
                    round(&db, &mut m, 3, &ctx);
                }
                m
            })
        };
        assert!(
            sync.wait_waiters(1, HANG / 2),
            "{ctx}: fixture: no step reached the sync of the manifest"
        );
        drop_it.send(()).unwrap();
        assert_eq!(
            dropper.recv_timeout(HANG / 4),
            Ok("dropped"),
            "{ctx}: the drop waits for the sync of the manifest"
        );
        assert_eq!(sync.waiting(), 1, "{ctx}: the sync is still stopped");
        assert_on_disk(&sim, &inputs, &format!("{ctx}: during the sync"));

        sync.open();
        let m = writer.join().unwrap();
        // Returns once no compaction runs or is due.
        db.compact().unwrap();
        assert_on_disk(&sim, &inputs, &format!("{ctx}: held by the get"));
        call.open();
        let set: BTreeSet<u64> = inputs.iter().copied().collect();
        assert!(
            wait_until(HANG / 2, || table_numbers(&sim).is_disjoint(&set)),
            "{ctx}: inputs {inputs:?} still on disk with no pin and no call live (tables {:?})",
            table_numbers(&sim)
        );
        assert!(get.join().unwrap().is_some(), "{ctx}: the held get");
        iter.join().unwrap();
        db.set_entry_cache_hook(None);
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data"));
        Arc::into_inner(db).expect("sole owner").close().unwrap();
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[], &ctx);
    })
}

#[test]
fn an_iterator_drop_does_not_wait_for_a_flush_install() {
    drop_during_an_install(Parked::Flush);
}

#[test]
fn an_iterator_drop_does_not_wait_for_a_compaction_install() {
    drop_during_an_install(Parked::Compaction);
}

/// In `Threads`, dropping the last holder of deferred inputs, with no
/// background step, no flush or compaction and no `close`, has the worker
/// purge them.
fn threads_purge_on_drop(kind: PinKind) {
    let ctx = format!("Threads purge on the holder's drop ({kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let o = pin_opts(Background::Threads);
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let (holder, inputs) = deferred(&db, &sim, kind, &mut m, &ctx);
        assert_on_disk(&sim, &inputs, &format!("{ctx}: while held"));
        drop(holder);
        let set: BTreeSet<u64> = inputs.iter().copied().collect();
        assert!(
            wait_until(HANG / 2, || table_numbers(&sim).is_disjoint(&set)),
            "{ctx}: inputs {inputs:?} still on disk after the drop (tables {:?})",
            table_numbers(&sim)
        );
        assert_gone(&sim, &inputs, &ctx);
        db.close().unwrap();
        reopen_holds(Arc::new(sim.clone()), &o, &m, &inputs, &[], &ctx);
    })
}

#[test]
fn threads_purge_on_drop_version() {
    threads_purge_on_drop(PinKind::Version);
}

#[test]
fn threads_purge_on_drop_iter() {
    threads_purge_on_drop(PinKind::Iter);
}

/// The size of the hidden versions in [`hidden_growth`]. A step into a frame reads it
/// with its last value, up to 256 KiB.
const HIDDEN: usize = 60 << 10;

/// Buffer growth during `next` is charged within that `next`.
///
/// One L0 table holds `a00..a19`, `m-key` and `z00..z19` (under a snapshot; small
/// values, but for `a19` and `z19`, whose values above 4 KiB end their frames), and,
/// written after the snapshot, a 60 KiB version of `m-key` and a 60 KiB `zz-hidden`:
/// both hidden at the snapshot, each the first of its frame.
///
/// - **Landing** (`exhaust` false): an iterator at the snapshot steps
///   from `a19` to `m-key`, past the hidden 60 KiB version (its table
///   source reads it): within that same `next`,
///   `memory_usage().metadata.live` rises by about 60 KiB. The value it
///   lands on is small, and fewer than 64 `next` calls ran.
/// - **Exhausting** (`exhaust` true): an iterator at the snapshot from
///   `z` steps from `z19` past the hidden `zz-hidden` and is exhausted:
///   that exhausting `next` updates the charge (about 60 KiB more).
///
/// Each case also records the charge with the buffers resynced (a
/// `seek`) as a fixture check that the buffers do hold the hidden bytes.
/// One test per case, so each fails on its own.
fn hidden_growth(mode: Background, exhaust: bool) {
    let ctx = format!("hidden growth charged within the next ({mode:?}, exhaust {exhaust})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.memtable_bytes = 8 << 20;
        o.l0_compaction_trigger = 64;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        for i in 0..19 {
            db.put(format!("a{i:02}").as_bytes(), b"small").unwrap();
        }
        db.put(b"a19", &value("ends a frame", 5_000)).unwrap();
        db.put(b"m-key", b"small").unwrap();
        for i in 0..19 {
            db.put(format!("z{i:02}").as_bytes(), b"small").unwrap();
        }
        db.put(b"z19", &value("ends a frame", 5_000)).unwrap();
        let snap = db.snapshot();
        db.put(b"m-key", &value("hidden", HIDDEN)).unwrap();
        db.put(b"zz-hidden", &value("hidden-end", HIDDEN)).unwrap();
        db.flush().unwrap();
        db.check_table_cache().unwrap();
        let live = || db.memory_usage().metadata.live;
        let base = live();
        let (lower, last): (&[u8], &[u8]) = if exhaust {
            (b"z", b"z19")
        } else {
            (b"", b"a19")
        };
        let mut it = db
            .iter(IterOptions::default().snapshot(&snap).lower_bound(lower))
            .unwrap();
        it.seek_to_first().unwrap();
        let mut nexts = 0;
        while it.key().is_some_and(|k| k < last) {
            it.next().unwrap();
            nexts += 1;
        }
        assert_eq!(it.key(), Some(last), "{ctx}: fixture");
        assert!(nexts + 1 < 64, "{ctx}: fixture: {} nexts", nexts + 1);
        let before = live();
        it.next().unwrap();
        let after = live();
        let resync: &[u8] = if exhaust {
            assert!(!it.valid(), "{ctx}: the iterator is exhausted");
            b"zz-hidden"
        } else {
            assert_eq!(it.key(), Some(&b"m-key"[..]), "{ctx}: the next key");
            assert_eq!(
                it.value(),
                Some(&b"small"[..]),
                "{ctx}: the visible version"
            );
            b"m-key"
        };
        it.seek(resync).unwrap();
        if exhaust {
            assert!(!it.valid(), "{ctx}: zz-hidden is hidden at the snapshot");
        }
        let resynced = live();
        eprintln!(
            "{ctx}: charge +{} B within the next, +{} B after a seek",
            after.saturating_sub(before),
            resynced.saturating_sub(before)
        );
        // The buffer held a page before, and then holds the hidden version with the page
        // of its keys.
        assert!(
            resynced >= before + HIDDEN as u64 - 64,
            "{ctx}: fixture: the buffers hold {} B more after passing the hidden version",
            resynced.saturating_sub(before)
        );
        assert!(
            after >= before + HIDDEN as u64 - 64,
            "{ctx}: the next past a hidden 60 KiB version charged {} B within that next (the \
             buffers hold {} B more): the growth is off the ledger while parked",
            after.saturating_sub(before),
            resynced.saturating_sub(before)
        );
        drop(it);
        assert_eq!(live(), base, "{ctx}: the iterator's charge outlives it");
        drop(snap);
        db.close().unwrap();
    })
}

per_mode!(hidden_growth_charged_landing, |m| hidden_growth(m, false));
per_mode!(hidden_growth_charged_exhausting, |m| hidden_growth(m, true));
