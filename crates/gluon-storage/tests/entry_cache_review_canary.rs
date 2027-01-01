//! Two schedules of the entry cache that need a thread parked inside a `get`, so they build only
//! with the cfg `gluon_canary`, in a target directory of their own:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test entry_cache_review_canary
//! ```
//!
//! # An absent entry with `vseq = 0` and a reader that loaded `S` first
//!
//! An `Absent` entry with `vseq = 0` says "no version exists" to every `S`. After a bottom
//! compaction with no snapshot dropped a key's tombstone `t` and its value `p`, a `get` at the
//! latest seq finds no version and fills such an entry. A reader R that loaded `S` with `p <= S <
//! t` before the delete still reads its pinned version, whose memtable holds `p`: its answer is
//! `p`. If it probes after the fill, the entry must not serve it absent.
//!
//! So a "no version found" result records as `vseq` the read's compaction floor, not 0, and a
//! reader below it falls through to its own version.
//!
//! R parks between its `S` load and its probe at a canary-only hook point,
//! `Point::CanarySeqLoaded`, reached only on a thread that opted in with
//! `canary::stop_at_pin(true)` (as `Point::CanaryPinned` is; both sit on the pin of a cached
//! `get`). `CanaryPinned` itself comes before the `S` load, too early for this schedule: an `S`
//! loaded after the delete is at least `t`, and absent is then right.
//!
//! # The fill's link count must rise before its stamp load
//!
//! A fill increments its stripe's linked count (`SeqCst`) before it loads the stamp; the writer
//! stores the stamp before it loads that count. One of the two then sees the other: the writer
//! finds the stripe non-empty and kills the pending entry, or the fill sees the stamp and kills
//! itself. If the increment came after the stamp load, neither might see the other.
//!
//! The schedule: fill F resolves at `s0`, inserts `PENDING` and loads the old stamp, then parks at
//! a canary-only hook point, `Point::CanaryStampLoaded` (between the stamp load and the `LIVE`
//! store, stripe write lock held), reached only on a thread that opted in with
//! `canary::stop_at_stamp(true)`. Writer W stores the stamp `s1`, then runs its kill and publish. F
//! goes on, then reader B reads at `s1`.
//!
//! - Without a canary, B reads `v1`.
//! - With the planted canary `Canary::LinkAfterStamp` on F's thread (the fill increments the linked
//!   count after `CanaryStampLoaded`, just before its `LIVE` store), W sees an empty stripe, skips
//!   the kill and publishes; F goes `LIVE` with `as_of = s0`, and B reads `v0`, stale.
//!
//! # The hooks used (canary builds only)
//!
//! - `entry_cache::Point::CanarySeqLoaded`
//! - `entry_cache::Point::CanaryStampLoaded`
//! - `entry_cache::canary::stop_at_stamp(bool)`
//! - `entry_cache::Canary::LinkAfterStamp`

#![cfg(gluon_canary)]

mod entry_cache_util;

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use entry_cache_util::{LONG, on, open, step_wait};
use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::entry_cache::canary::{Canary, plant, stop_at_pin, stop_at_stamp};
use gluon_storage::entry_cache::{Hook, Point};
use gluon_storage::fs::SimFs;

const K: &[u8] = b"review-key";
const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

/// Threads parked by a [`parker`] hook: where they arrive, and a token
/// channel per thread to let each go on.
struct Parking {
    arrived: Receiver<(String, Point)>,
    go: HashMap<&'static str, Sender<()>>,
}

impl Parking {
    /// Waits (hang guard [`LONG`]) for `name` to park at `at`.
    fn wait(&self, name: &str, at: Point) {
        let got = self
            .arrived
            .recv_timeout(LONG)
            .unwrap_or_else(|_| panic!("{name} never reached {at:?}"));
        assert_eq!(got, (name.to_owned(), at), "parked out of order");
    }

    fn go(&self, name: &str) {
        self.go[name].send(()).unwrap();
    }
}

/// A hook that parks each (thread name, point) of `at`: it reports the
/// arrival, then waits for that thread's token. Other threads and points
/// pass through.
fn parker(at: &'static [(&'static str, Point)]) -> (Hook, Parking) {
    let (atx, arx) = channel::<(String, Point)>();
    let mut go = HashMap::new();
    let mut wait = HashMap::new();
    for (name, _) in at {
        if !go.contains_key(name) {
            let (gtx, grx) = channel::<()>();
            go.insert(*name, gtx);
            wait.insert(*name, Mutex::new(grx));
        }
    }
    let arrived = Mutex::new(atx);
    let hook: Hook = Arc::new(move |p: Point| {
        let Some(name) = thread::current().name().map(str::to_owned) else {
            return;
        };
        if !at.iter().any(|(n, q)| *n == name && *q == p) {
            return;
        }
        arrived.lock().unwrap().send((name.clone(), p)).unwrap();
        wait[name.as_str()].lock().unwrap().recv().unwrap();
    });
    (hook, Parking { arrived: arx, go })
}

/// Runs `f` on a helper thread, panicking if it does not return within
/// [`LONG`] (a hang guard; the passing case does not depend on it).
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(LONG)
        .unwrap_or_else(|_| panic!("{what} did not return in {LONG:?}"))
}

fn db(mode: Background) -> Arc<Db> {
    Arc::new(open(Arc::new(SimFs::new()), on(mode)).unwrap())
}

// ---------------------------------------------------------------------------
// L1

#[test]
fn a_reader_that_loaded_s_before_a_delete_and_a_bottom_compaction_reads_its_version() {
    for mode in MODES {
        let db = db(mode);
        let p = db.put(K, b"p").unwrap();
        let (hook, park) = parker(&[("R", Point::CanarySeqLoaded)]);
        db.set_entry_cache_hook(Some(hook));

        // 1-2. R pins the version (its memtable holds `p`), loads `S = p`
        //      and parks before its probe.
        let d = Arc::clone(&db);
        let r = thread::Builder::new()
            .name("R".into())
            .spawn(move || {
                stop_at_pin(true);
                d.get(K).unwrap()
            })
            .unwrap();
        park.wait("R", Point::CanarySeqLoaded);

        // 3. The delete.
        let t = db.delete(K).unwrap();
        assert!(t > p);

        // 4. A bottom compaction with no snapshot drops `t` and `p`. It is installed, and
        //    then waits for R before it deletes its input: R's version holds the memtable's
        //    place, and since the flush that is the table.
        let d = Arc::clone(&db);
        let compacting = thread::spawn(move || d.compact_all().unwrap());
        let installed = || db.stats().background.compactions_total().count > 0;
        let start = Instant::now();
        while !installed() {
            assert!(
                start.elapsed() < LONG,
                "{mode:?}: no compaction in {LONG:?}"
            );
            thread::yield_now();
        }
        let shape = db.shape();
        assert!(
            shape.imms == 0 && shape.entries.iter().all(|&e| e == 0),
            "{mode:?}: fixture: the compaction kept entries: {shape:?}"
        );

        // 5. Another thread's get at the latest seq finds no version and fills an absent entry. A
        //    first absent miss records only the key's ghost, so it misses twice: the second fills.
        let d = Arc::clone(&db);
        let got = within("the first miss", move || d.get(K).unwrap());
        assert_eq!(got, None, "{mode:?}");
        let d = Arc::clone(&db);
        let got = within("the filling get", move || d.get(K).unwrap());
        assert_eq!(got, None, "{mode:?}");
        let e = db
            .entry_cache_peek(K)
            .unwrap_or_else(|| panic!("{mode:?}: fixture: the get filled nothing"));
        assert!(
            e.value.is_none() && e.as_of >= t,
            "{mode:?}: fixture: {e:?}"
        );

        // 6. R probes at `S = p`.
        park.go("R");
        let got = r.join().unwrap();
        within("compact_all, without R", move || compacting.join().unwrap());
        assert_eq!(
            got,
            Some(b"p".to_vec()),
            "{mode:?}: R loaded S = {p} before the delete at {t}; its pinned \
             version holds p, but the absent entry {e:?} (no version found \
             after the compaction) served it"
        );
        db.set_entry_cache_hook(None);
        assert_eq!(db.get(K).unwrap(), None, "{mode:?}: latest");
        assert_eq!(db.get(K).unwrap(), None, "{mode:?}: latest, again");
    }
}

// ---------------------------------------------------------------------------
// L2

/// Runs the L2 schedule with `m` planted on F's thread; returns what B
/// read at `s1` and whether W returned while F was parked.
fn link_race(mode: Background, m: Option<Canary>) -> (Option<Vec<u8>>, bool) {
    let db = db(mode);
    let s0 = db.put(K, b"v0").unwrap();
    let (hook, park) = parker(&[("F", Point::CanaryStampLoaded), ("W", Point::WriteStamped)]);
    db.set_entry_cache_hook(Some(hook));

    // F resolves at `s0`, inserts PENDING, loads the stamp (not above
    // `s0`) and parks holding the stripe lock.
    let d = Arc::clone(&db);
    let f = thread::Builder::new()
        .name("F".into())
        .spawn(move || {
            stop_at_stamp(true);
            plant(m);
            d.get(K).unwrap()
        })
        .unwrap();
    park.wait("F", Point::CanaryStampLoaded);

    // W stores the stamp `s1` (after F's load), then kills and publishes.
    let (wtx, wrx) = channel();
    let d = Arc::clone(&db);
    let w = thread::Builder::new()
        .name("W".into())
        .spawn(move || {
            let s1 = d.put(K, b"v1").unwrap();
            let _ = wtx.send(s1);
            s1
        })
        .unwrap();
    park.wait("W", Point::WriteStamped);
    park.go("W");
    // With the canary W never waits for F, so it is waited for in full;
    // without it W may wait for F's stripe lock, and is given a moment to
    // get there (which order ran does not change what is asserted).
    let wait = if m.is_some() { LONG } else { step_wait() };
    let early = wrx.recv_timeout(wait).is_ok();
    if m.is_some() {
        assert!(early, "{mode:?}: with {m:?} W waited for the parked fill");
    }

    park.go("F");
    assert_eq!(f.join().unwrap(), Some(b"v0".to_vec()), "{mode:?}: F at s0");
    let s1 = w.join().unwrap();
    assert!(s1 > s0);
    db.set_entry_cache_hook(None);
    (db.get(K).unwrap(), early)
}

#[test]
fn a_writer_never_publishes_past_a_fill_parked_after_its_stamp_load() {
    for mode in MODES {
        let (b, early) = link_race(mode, None);
        assert_eq!(
            b,
            Some(b"v1".to_vec()),
            "{mode:?}: B read stale at s1 (W returned while F was parked: {early})"
        );
    }
}

#[test]
fn the_link_after_stamp_canary_serves_a_stale_read() {
    for mode in MODES {
        let (b, _) = link_race(mode, Some(Canary::LinkAfterStamp));
        assert_eq!(
            b,
            Some(b"v0".to_vec()),
            "{mode:?}: the LinkAfterStamp canary went unseen: B read {b:?}"
        );
    }
}
