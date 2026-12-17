//! Slice 059b review 1, L2 (`the design notes`
//! §9): no false stop-trigger error while an L0 compaction is in flight.
//! While an L0 compaction is claimed, a write at the stop trigger keeps
//! waiting; the bad-table error is reported only when no compaction that
//! could shrink L0 is running.
//!
//! The store (`isolate_review1_util`, `Threads`, L0 triggers 2 and 4): the
//! middle L1 table `T` rots one key page at rest.
//!
//! 1. `A1` (keys above every L1 key) is flushed: L0 holds 1 table.
//! 2. `compact_all` reads `T` (its L0 step takes every L1 table) and
//!    isolates it; `A1` stays in L0.
//! 3. A [`HookFs`] gate holds every read of `A1`. `A2` (keys above every
//!    L1 key) is flushed: L0 holds 2, and the worker claims the L0
//!    compaction `{A1, A2}` (no L1 input, so no bad one), which is held at
//!    its first read of `A1`.
//! 4. `A3` (high keys) and `B` (keys inside `T`'s range) are flushed while
//!    the job is held: L0 holds 4, the stop trigger, and an L0 pick of the
//!    current version (every L0 table and the L1 tables their union
//!    overlaps) includes `T`.
//! 5. A writer `W` starts a write. It must wait: the claimed compaction
//!    will take `A1` and `A2` out of L0.
//! 6. Once `W` is seen waiting, the job is released; it installs, L0 holds
//!    2, and `W`'s write succeeds.
//!
//! **Seeing `W` wait, deterministically.** A writer that waits on L0
//! raises the store's stall flag (slice 046, "stall promotion": it raises
//! it on entering `wait_for_l0`, before its first check), and while the
//! flag is up every background-class table read counts in
//! `IoStats::promotions`. The test probes with a background-class `get`
//! (`fs::gate::with_class`) of a key in the first L1 table (no block cache,
//! so it reads the table) until either `W` has returned or the count has
//! risen. Nothing else stalls in the store, and no other background read
//! runs (the flush worker is idle, the compaction worker held), so a rise
//! is `W` waiting.
//!
//! Today `W` returns `Corruption` at once (the pick of the current version
//! includes `T`): the test fails there. The one schedule this cannot rule
//! out is the released job running to its install inside the few
//! instructions between `W` raising the flag and taking the state lock for
//! its first check; then `W` would see L0 below the stop trigger under
//! either code (a missed red, never a false failure of correct code).

mod audit_util;
mod bg_util;
mod isolate_review1_util;
mod isolate_util;
mod verify_util;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::gate::{IoClass, with_class};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Error};

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, wait_until, within};
use isolate_review1_util::{
    STOP, fresh, index_range, l0, l1_tables, opts, rot_key_page, round_value, value,
};
use isolate_util::{
    HANG, assert_bad, guarded, is_corruption, listed_tables, names_table, write_synced,
};
use verify_util::{dir, key};

/// Keys above every key of the base store.
const HIGH: u64 = 100_000;

fn write_flush(db: &Db, keys: impl Iterator<Item = u64>, round: u64, ctx: &str) {
    let pairs: Vec<_> = keys
        .map(|i| (key(i), Some(round_value(i, round))))
        .collect();
    write_synced(db, &pairs).unwrap_or_else(|e| panic!("{ctx}: round {round}: write: {e}"));
    db.flush()
        .unwrap_or_else(|e| panic!("{ctx}: round {round}: flush: {e}"));
}

/// The table flushed by `f`: the one table file it added.
fn flushed(fs: &SimFs, f: impl FnOnce()) -> PathBuf {
    let before: BTreeSet<String> = listed_tables(fs);
    f();
    let after = listed_tables(fs);
    let new: Vec<&String> = after.difference(&before).collect();
    assert_eq!(new.len(), 1, "test bug: one new table, got {new:?}");
    dir().join(new[0])
}

#[test]
fn write_waits_for_an_inflight_l0_compaction() {
    guarded("L2, in-flight L0 compaction", body);
}

fn body() {
    let fs = fresh();
    let ts = l1_tables(&fs);
    assert!(ts.len() >= 5, "test bug: {} L1 tables", ts.len());
    let t = ts[ts.len() / 2].clone();
    let (p, rot) = rot_key_page(&fs, &t, 0.5);
    let (lo, hi) = index_range(&t);
    let probe = index_range(&ts[0]).0 + 1;
    let ctx = format!(
        "L2 (Threads): {rot:?}: key page {p} of L1 table {} (keys {lo}..={hi})",
        t.name
    );

    let hook = HookFs::over(&fs);
    let hfs: Arc<dyn Fs> = hook.clone();
    let db = Arc::new(
        Db::open(hfs, dir(), opts(Background::Threads))
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}")),
    );
    let gate = Gate::new();
    // Dropped before `db`: a failing test never leaves the worker held.
    let _open = OpenOnDrop(Arc::clone(&gate));

    // 1. A1, above every L1 key.
    let a1 = flushed(&fs, || {
        write_flush(&db, HIGH..HIGH + 50, 1, &ctx);
    });
    assert_eq!(l0(&db), 1, "{ctx}: L0 after A1: {:?}", db.shape());

    // 2. compact_all isolates T; A1 stays in L0.
    let e = db.compact_all().expect_err(&format!(
        "{ctx}: compact_all over the corrupt table must fail"
    ));
    assert!(
        is_corruption(&e),
        "{ctx}: compact_all: want Corruption, got {e:?}"
    );
    assert!(
        names_table(&e.to_string(), t.meta.number),
        "{ctx}: compact_all's error does not name {}: {e}",
        t.name
    );
    assert_bad(&db, t.meta.number, 1, &ctx);
    assert_eq!(l0(&db), 1, "{ctx}: L0 after the failed compact_all");

    // 3. Hold every read of A1, then flush A2: the worker claims {A1, A2}.
    {
        let (gate, a1) = (Arc::clone(&gate), a1.clone());
        hook.set_hook(move |ev| {
            if let Ev::Read { path, .. } = ev
                && *path == a1.as_path()
            {
                gate.pass();
            }
            Ok(())
        });
    }
    write_flush(&db, HIGH + 50..HIGH + 100, 2, &ctx);
    assert!(
        gate.wait_waiters(1, HANG),
        "{ctx}: the L0 compaction of A1 and A2 never read A1 ({:?})",
        db.shape()
    );

    // 4. A3 (high) and B (inside T's range) while the job is held.
    write_flush(&db, HIGH + 100..HIGH + 150, 3, &ctx);
    write_flush(&db, [lo, (lo + hi) / 2, hi].into_iter(), 4, &ctx);
    assert_eq!(
        l0(&db),
        STOP,
        "test bug: L0 must be at the stop trigger: {:?}",
        db.shape()
    );
    assert_eq!(gate.waiting(), 1, "test bug: the job must still be held");

    // 5. W writes at the stop trigger, with the job in flight.
    let p0 = db.io_stats().promotions;
    let w = {
        let db = Arc::clone(&db);
        std::thread::spawn(move || -> Result<u64, Error> {
            write_synced(&db, &[(key(HIGH + 1_000), Some(value(HIGH + 1_000)))])
        })
    };
    let mut probes = 0u64;
    let seen = wait_until(HANG, || {
        if w.is_finished() {
            return true;
        }
        probes += 1;
        let got = with_class(IoClass::Background, || db.get(&key(probe)));
        assert_eq!(
            got.as_ref().ok().and_then(|v| v.as_deref()),
            Some(&value(probe)[..]),
            "{ctx}: the probe get of base key {probe}: {got:?}"
        );
        db.io_stats().promotions > p0
    });
    assert!(
        seen,
        "{ctx}: W neither returned nor stalled ({probes} probes)"
    );
    if w.is_finished() {
        let r = w.join().expect("W panicked");
        panic!(
            "{ctx}: with L0 at the stop trigger and an L0 compaction in flight (which will take \
             A1 and A2 out of L0), the write must wait for it, not return: got {r:?}"
        );
    }

    // 6. Release the job: it installs, L0 drops below the stop trigger,
    //    and W's write succeeds.
    gate.open();
    let r = within(&format!("{ctx}: W after the release"), HANG, move || {
        w.join().expect("W panicked")
    });
    r.unwrap_or_else(|e| panic!("{ctx}: W's write after the in-flight compaction installed: {e}"));
    assert!(
        l0(&db) < STOP,
        "{ctx}: L0 after the in-flight job installed: {:?}",
        db.shape()
    );
    let got = db
        .get(&key(HIGH + 1_000))
        .unwrap_or_else(|e| panic!("{ctx}: get of W's key: {e}"));
    assert_eq!(got, Some(value(HIGH + 1_000)), "{ctx}: W's write");
    assert_bad(&db, t.meta.number, 1, &ctx);
    hook.clear_hook();
    let db = Arc::try_unwrap(db).unwrap_or_else(|_| panic!("{ctx}: the only handle"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
