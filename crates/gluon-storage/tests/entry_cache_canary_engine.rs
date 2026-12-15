//! Slice 025 (design 04 §4.8 "Canaries", ruling 1): implementer's check
//! that each of the five `entry_cache::Canary` knobs, planted in the
//! engine, serves a stale answer under one schedule driven by the hooks,
//! and that the same schedule without the knob does not. The test-author
//! pass of ruling 1 owns the full canary runs; this is the knob's smoke
//! test.
//!
//! Compiled only with the cfg `gluon_canary`, in a target directory of its
//! own:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --test entry_cache_canary_engine
//! ```
//!
//! A planted bug applies to the thread that planted it: the writer's bugs
//! are planted on the writing thread, the reader's on the reading thread.

#![cfg(gluon_canary)]

mod entry_cache_util;
mod rdel_e2e_util;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;

use entry_cache_util::{on, open};
use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::entry_cache::canary::{Canary, plant};
use gluon_storage::entry_cache::{Hook, Point};
use gluon_storage::fs::SimFs;

const K: &[u8] = b"k";

/// Parks the thread named by [`parker`] at its points, one at a time.
struct Park {
    arrived: Mutex<Sender<Point>>,
    go: Mutex<Receiver<()>>,
}

/// A hook that parks thread `name` at each of `at`: it sends the point
/// on the first channel, then waits for a token on the second.
fn parker(name: &'static str, at: &'static [Point]) -> (Hook, Receiver<Point>, Sender<()>) {
    let (atx, arx) = channel();
    let (gtx, grx) = channel();
    let p = Arc::new(Park {
        arrived: Mutex::new(atx),
        go: Mutex::new(grx),
    });
    let hook: Hook = Arc::new(move |pt: Point| {
        if thread::current().name() == Some(name) && at.contains(&pt) {
            p.arrived.lock().unwrap().send(pt).unwrap();
            p.go.lock().unwrap().recv().unwrap();
        }
    });
    (hook, arx, gtx)
}

fn db() -> Arc<Db> {
    Arc::new(open(Arc::new(SimFs::new()), on(Background::Inline)).unwrap())
}

/// Each case returns whether a read was stale.
///
/// `LiveInsert`, HC §3.3's variant (§4.4): A resolves at `s0`, the write
/// runs whole (its kill finds nothing), A inserts, and a new reader probes
/// before A checks the stamp. Without the knob A holds the stripe lock at
/// `FillInserted`, so the new reader is not run there.
fn live_insert(m: Option<Canary>) -> bool {
    let db = db();
    db.put(K, b"v0").unwrap();
    let (hook, arr, go) = parker("A", &[Point::FillResolved, Point::FillInserted]);
    db.set_entry_cache_hook(Some(hook));
    let d = Arc::clone(&db);
    let a = thread::Builder::new()
        .name("A".into())
        .spawn(move || {
            plant(m);
            d.get(K).unwrap()
        })
        .unwrap();
    assert_eq!(arr.recv().unwrap(), Point::FillResolved);
    db.put(K, b"v1").unwrap();
    go.send(()).unwrap();
    // Without the canary A holds the stripe lock at FillInserted; B would
    // block. Only probe while A is parked in the canary case.
    assert_eq!(arr.recv().unwrap(), Point::FillInserted);
    let b = if m.is_some() {
        db.get(K).unwrap()
    } else {
        Some(b"v1".to_vec())
    };
    go.send(()).unwrap();
    a.join().unwrap();
    let after = db.get(K).unwrap();
    b != Some(b"v1".to_vec()) || after != Some(b"v1".to_vec())
}

/// `SkipStampWhenEmpty`: A resolves at `s0`, a write to the key on an
/// empty cache, then A fills.
fn skip_stamp(m: Option<Canary>) -> bool {
    let db = db();
    db.put(K, b"v0").unwrap();
    let (hook, arr, go) = parker("A", &[Point::FillResolved]);
    db.set_entry_cache_hook(Some(hook));
    let d = Arc::clone(&db);
    let a = thread::Builder::new()
        .name("A".into())
        .spawn(move || d.get(K).unwrap())
        .unwrap();
    assert_eq!(arr.recv().unwrap(), Point::FillResolved);
    let d = Arc::clone(&db);
    thread::spawn(move || {
        plant(m);
        d.put(K, b"v1").unwrap();
    })
    .join()
    .unwrap();
    go.send(()).unwrap();
    a.join().unwrap();
    db.get(K).unwrap() != Some(b"v1".to_vec())
}

/// `PublishBeforeKill`: a cached key is written; a reader runs while the
/// writer is parked after its publish (knob) or before it (no knob).
fn publish_before_kill(m: Option<Canary>) -> bool {
    let db = db();
    db.put(K, b"v0").unwrap();
    assert_eq!(db.get(K).unwrap(), Some(b"v0".to_vec()));
    assert!(db.entry_cache_peek(K).is_some());
    let at: &'static [Point] = if m.is_some() {
        &[Point::CanaryPublished]
    } else {
        &[Point::WriteKilled]
    };
    let (hook, arr, go) = parker("W", at);
    db.set_entry_cache_hook(Some(hook));
    let d = Arc::clone(&db);
    let w = thread::Builder::new()
        .name("W".into())
        .spawn(move || {
            plant(m);
            d.put(K, b"v1").unwrap()
        })
        .unwrap();
    arr.recv().unwrap();
    // B started after the publish (canary) or before it (correct): a stale
    // read is one that sees v0 at a seq that includes v1.
    let s = db.snapshot().seq();
    let got = db.get(K).unwrap();
    go.send(()).unwrap();
    let s1 = w.join().unwrap();
    s >= s1 && got != Some(b"v1".to_vec())
}

/// `ProbeBeforeLoad`: B probes a live entry, the key is written, then B
/// loads `S`.
fn probe_before_load(m: Option<Canary>) -> bool {
    let db = db();
    db.put(K, b"v0").unwrap();
    db.get(K).unwrap();
    let (hook, arr, go) = parker("B", &[Point::CanaryProbed]);
    db.set_entry_cache_hook(Some(hook));
    let d = Arc::clone(&db);
    let b = thread::Builder::new()
        .name("B".into())
        .spawn(move || {
            plant(m);
            d.get(K).unwrap()
        })
        .unwrap();
    if m.is_some() {
        arr.recv().unwrap();
        db.put(K, b"v1").unwrap();
        go.send(()).unwrap();
        b.join().unwrap() != Some(b"v1".to_vec())
    } else {
        b.join().unwrap();
        false
    }
}

/// `FillFromSnapshot`: a snapshot read from before a write fills, then a
/// get at the latest seq.
fn fill_from_snapshot(m: Option<Canary>) -> bool {
    let db = db();
    db.put(K, b"v0").unwrap();
    let snap = db.snapshot();
    db.put(K, b"v1").unwrap();
    plant(m);
    assert_eq!(db.get_at(&snap, K).unwrap(), Some(b"v0".to_vec()));
    plant(None);
    db.get(K).unwrap() != Some(b"v1".to_vec())
}

/// A schedule: whether it read stale, with the knob given planted.
type Case = fn(Option<Canary>) -> bool;

#[test]
fn each_canary_is_caught_and_the_engine_is_not() {
    let cases: [(&str, Case, Canary); 5] = [
        ("live_insert", live_insert, Canary::LiveInsert),
        ("skip_stamp", skip_stamp, Canary::SkipStampWhenEmpty),
        (
            "publish_before_kill",
            publish_before_kill,
            Canary::PublishBeforeKill,
        ),
        (
            "probe_before_load",
            probe_before_load,
            Canary::ProbeBeforeLoad,
        ),
        (
            "fill_from_snapshot",
            fill_from_snapshot,
            Canary::FillFromSnapshot,
        ),
    ];
    for (name, f, c) in cases {
        assert!(!f(None), "{name}: the engine read stale");
        assert!(f(Some(c)), "{name}: the canary was not caught");
        eprintln!("{name}: caught");
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.3 and §4.9: the range-delete canaries of the entry cache
// (`page::canary`), planted in the engine. New functions only.

fn caught(name: &str, f: fn(), c: gluon_storage::page::canary::Canary) {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    gluon_storage::page::canary::plant(None);
    f();
    gluon_storage::page::canary::plant(Some(c));
    let r = catch_unwind(AssertUnwindSafe(f));
    gluon_storage::page::canary::plant(None);
    assert!(r.is_err(), "{name}: the canary {c:?} was not caught");
    eprintln!("{name}: {c:?} caught");
}

/// `EpochAfterPublish` fails `filler_parked_across_range_delete`;
/// `ProbeIgnoresEpoch` fails the probe test. Each passes unplanted.
#[test]
fn range_delete_canaries_are_caught_and_the_engine_is_not() {
    use gluon_storage::page::canary::Canary as Rd;
    caught(
        "filler_parked_across_range_delete",
        rdel_e2e_util::ec::filler_parked_across_range_delete,
        Rd::EpochAfterPublish,
    );
    caught(
        "probe_refuses_entries_filled_before",
        rdel_e2e_util::ec::probe_refuses_entries_filled_before,
        Rd::ProbeIgnoresEpoch,
    );
}
