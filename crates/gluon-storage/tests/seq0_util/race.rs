//! Slice 060 §4.2 races, deterministic through hooks (shared by
//! `tests/seq0_race.rs` and the `Seq0FillsZero` canary of
//! `tests/seq0_canary.rs`, each including it with `#[path]` next to
//! `mod bg_util; mod seq0_util;`). Every wait is on a channel or a gate: no
//! sleep, no timeout.
//!
//! - 4.2.1 and 4.2.2 park the compaction of a `compact_all` at its first
//!   output table create (a `HookFs` hook): after the job's `oldest` was
//!   taken (at pick time, §2.1 Z2), before any entry is merged.
//! - 4.2.3 parks a reader at `entry_cache::Point::GetSeqLoaded` (new in
//!   this slice: a cached `get` loaded `S` and is about to probe). At the
//!   red commit the point is declared but never reached, so the reader
//!   does not park and the test fails saying so.

#![allow(dead_code)]

use std::sync::{Arc, mpsc};
use std::thread;

use gluon_storage::entry_cache::{Point, State};
use gluon_storage::fs::{Fs, SimFs};

use crate::bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_table};
use crate::seq0_util::*;

/// What a parked thread reports.
enum Msg<T> {
    Parked,
    Done(T),
}

/// A lean store over a `HookFs`, with `n` keys written, overwritten and
/// partly deleted across two flushes; the memtable flushed.
fn hooked_store(ctx: &str, n: u64) -> (Store, Arc<HookFs>) {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let mut s = Store::with_fs(sim, fs, opts(true), ctx);
    for i in 0..n {
        let k = key(i);
        s.put(&k, &val(&k, i, 40 + (i as usize * 13) % 200));
    }
    s.flush();
    for i in (0..n).step_by(3) {
        let k = key(i);
        s.put(&k, &val(&k, 500 + i, 30));
    }
    for i in (0..n).step_by(7) {
        s.del(&key(i));
    }
    s.range(&key(n / 2), Some(&key(n / 2 + 5)));
    s.flush();
    (s, hook)
}

/// Runs `compact_all` on a thread, parked at its first output create;
/// runs `mid` while it is parked; then lets it finish.
fn compact_all_parked(s: &Store, hook: &Arc<HookFs>, mid: impl FnOnce()) {
    let gate = Gate::new();
    let (tx, rx) = mpsc::channel::<Msg<gluon_storage::Result<()>>>();
    {
        let (gate, tx) = (Arc::clone(&gate), tx.clone());
        let parked = std::sync::atomic::AtomicBool::new(false);
        hook.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_table(p)
                && !parked.swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                let _ = tx.send(Msg::Parked);
                gate.pass();
            }
            Ok(())
        });
    }
    let db = s.db();
    thread::scope(|sc| {
        let _open = OpenOnDrop(Arc::clone(&gate));
        sc.spawn(move || {
            let _ = tx.send(Msg::Done(db.compact_all()));
        });
        match rx.recv().expect("the compaction thread reports") {
            Msg::Parked => {}
            Msg::Done(r) => panic!("{}: compact_all created no table ({r:?})", s.ctx),
        }
        mid();
        gate.open();
        match rx.recv().expect("the compaction thread reports") {
            Msg::Done(r) => r.unwrap_or_else(|e| panic!("{}: compact_all: {e}", s.ctx)),
            Msg::Parked => unreachable!(),
        }
    });
    hook.clear_hook();
}

/// 4.2.1: a snapshot taken after the compaction loaded `oldest`, before
/// the merge. Its seq is at least the `oldest` used (no write ran between
/// the start and the snapshot, so `oldest` is the last seq; `compact_all`
/// holds the writer, so no write can run while it is parked). After the
/// merge, writes go above it; its reads equal the model at its seq, and
/// the bottom is the rule's at that `oldest`.
pub fn snapshot_taken_mid_merge() {
    let ctx = "4.2.1";
    let (mut s, hook) = hooked_store(ctx, 120);
    let oldest = s.m.last;
    let mut snap = None;
    compact_all_parked(&s, &hook, || {
        snap = Some(s.db().snapshot());
    });
    let snap = snap.expect("the snapshot");
    assert!(
        snap.seq() >= oldest,
        "{ctx}: the snapshot's seq {} is below the compaction's oldest {oldest}",
        snap.seq()
    );
    let ts = s.bottom();
    let want = expected_bottom(&s.m, oldest, true);
    assert_bottom(
        &all_entries(&ts),
        &want,
        &format!("{ctx}: the bottom at oldest {oldest}"),
    );
    for i in (0..120u64).step_by(5) {
        let k = key(i);
        s.put(&k, &val(&k, 9_000 + i, 25));
    }
    s.del(&key(1));
    s.check_reads(&[&snap], &[], "the snapshot taken mid-merge, newer writes");
    s.flush();
    s.check_reads(&[&snap], &[], "the snapshot taken mid-merge, flushed");
    drop(snap);
}

/// 4.2.2: a snapshot released mid-merge changes nothing: the compaction
/// keeps the `oldest` it took at its start (the snapshot's seq), so the
/// versions above it keep their seqs.
pub fn snapshot_released_mid_merge() {
    let ctx = "4.2.2";
    let (mut s, hook) = hooked_store(ctx, 120);
    let snap = s.db().snapshot();
    let at = snap.seq();
    for i in (0..120u64).step_by(2) {
        let k = key(i);
        s.put(&k, &val(&k, 7_000 + i, 35));
    }
    s.del(&key(3));
    s.flush();
    let mut snap = Some(snap);
    compact_all_parked(&s, &hook, || {
        drop(snap.take());
    });
    let want = expected_bottom(&s.m, at, true);
    assert!(
        want.iter().any(|e| e.1 > at),
        "test bug: no version above the snapshot"
    );
    assert_bottom(
        &all_entries(&s.bottom()),
        &want,
        &format!("{ctx}: the bottom at the oldest taken at the start ({at})"),
    );
    s.check_reads(&[], &[], "after the merge");
}

/// 4.2.3: the stalled reader (§2.2 row 2). Reader R loads `S` (k = v0
/// then) and parks before its probe. Then: put k = v at p > S, flush,
/// `compact_all` (k zeroed to k@0), and reader B fills k. Resumed, R must
/// return v0, its answer at `S`, not v.
///
/// A `VersionPin` is held across the compaction so it defers deleting its
/// inputs instead of waiting for R's pin (which would never be released).
pub fn stalled_reader() {
    let ctx = "4.2.3";
    let mut s = Store::new(crate::seq0_util::cases::cache_opts(), ctx);
    let k = b"stalled".to_vec();
    let v0 = val(&k, 1, 70);
    let v = val(&k, 2, 70);
    s.put(&k, &v0);
    for i in 0..30u64 {
        let o = key(i);
        s.put(&o, &val(&o, i, 40));
    }
    s.flush();
    let gate = Gate::new();
    let (tx, rx) = mpsc::channel::<Msg<Option<Vec<u8>>>>();
    {
        let (gate, tx) = (Arc::clone(&gate), tx.clone());
        s.db().set_entry_cache_hook(Some(Arc::new(move |pt: Point| {
            if pt == Point::GetSeqLoaded && thread::current().name() == Some("reader-R") {
                let _ = tx.send(Msg::Parked);
                gate.pass();
            }
        })));
    }
    let r_answer = thread::scope(|sc| {
        let _open = OpenOnDrop(Arc::clone(&gate));
        let db = s.db();
        let kr = k.clone();
        thread::Builder::new()
            .name("reader-R".into())
            .spawn_scoped(sc, move || {
                let _ = tx.send(Msg::Done(db.get(&kr).expect("R's get")));
            })
            .expect("spawn R");
        match rx.recv().expect("R reports") {
            Msg::Parked => {}
            Msg::Done(a) => panic!(
                "{ctx}: reader R never reached Point::GetSeqLoaded (it returned {:?} without \
                 parking): the hook point is not wired",
                a.map(|x| x.len())
            ),
        }
        let pin = s.db().pin_version();
        let p = s.db().put(&k, &v).expect("put k = v");
        s.flush();
        s.compact_all();
        let ents = all_entries(&s.bottom());
        assert!(
            ents.iter()
                .any(|(ek, es, ev)| *ek == k && *es == 0 && ev.as_deref() == Some(&v[..])),
            "{ctx}: k = v @{p} is not zeroed at the bottom"
        );
        // Reader B fills k (v, the zeroed version).
        let mut filled = false;
        for _ in 0..3 {
            assert_eq!(
                s.db().get(&k).expect("B's get"),
                Some(v.clone()),
                "{ctx}: B's get"
            );
            if s.db()
                .entry_cache_peek(&k)
                .is_some_and(|e| e.state == State::Live)
            {
                filled = true;
                break;
            }
        }
        assert!(filled, "{ctx}: B's gets filled no live entry");
        gate.open();
        let a = match rx.recv().expect("R reports") {
            Msg::Done(a) => a,
            Msg::Parked => unreachable!(),
        };
        drop(pin);
        a
    });
    s.db().set_entry_cache_hook(None);
    assert_eq!(
        r_answer.as_deref(),
        Some(&v0[..]),
        "{ctx}: the stalled reader returned the zeroed version's value through B's fill \
         (want v0, its answer at S)"
    );
}
