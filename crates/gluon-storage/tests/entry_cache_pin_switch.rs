//! Slice 025, decision 1 (review ruling): a memtable switch between the
//! two loads of `Core::pin` (the version, then `S`) must not leave a stale
//! entry in the entry cache.
//!
//! A reader that loaded the version before the switch and `S` after it
//! reads the store as of the switch: a write to its key in the new
//! memtable, at or below `S`, is not in what it read. A fill of that
//! answer with `as_of = S` would be `LIVE` (the write's stamp is not above
//! `S`, and its kill ran before the fill) and wrong for every reader at
//! `S` or later. The guard skips the fill unless the memtable loaded again
//! after the read is the pinned one.
//!
//! The schedule needs the `CanaryPinned` hook between the two loads, which
//! exists only in canary builds and runs only on a thread that opted in
//! with `canary::stop_at_pin`:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --test entry_cache_pin_switch
//! ```

#![cfg(gluon_canary)]

mod entry_cache_util;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;

use entry_cache_util::{on, open};
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Hook, Point, canary};
use gluon_storage::fs::SimFs;

const K: &[u8] = b"switch-key";

/// A hook that parks the thread named `A` at `CanaryPinned`: it reports
/// the arrival, then waits for a token.
fn park_a() -> (Hook, Receiver<()>, Sender<()>) {
    let (atx, arx) = channel::<()>();
    let (gtx, grx) = channel::<()>();
    let arrived = Mutex::new(atx);
    let go = Mutex::new(grx);
    let hook: Hook = Arc::new(move |p: Point| {
        if p == Point::CanaryPinned && thread::current().name() == Some("A") {
            arrived.lock().unwrap().send(()).unwrap();
            go.lock().unwrap().recv().unwrap();
        }
    });
    (hook, arx, gtx)
}

#[test]
fn a_memtable_switch_between_the_pin_loads_fills_nothing_stale() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let db = Arc::new(open(Arc::new(SimFs::new()), on(mode)).unwrap());
        let s0 = db.put(K, b"v0").unwrap();
        let (hook, arrived, go) = park_a();
        db.set_entry_cache_hook(Some(hook));

        // A loads the version (its memtable holds v0) and parks.
        let d = Arc::clone(&db);
        let a = thread::Builder::new()
            .name("A".into())
            .spawn(move || {
                canary::stop_at_pin(true);
                d.get(K).unwrap()
            })
            .unwrap();
        arrived.recv().unwrap();

        // The switch: the memtable is sealed and flushed, then the key is
        // written into the new memtable.
        db.flush().unwrap();
        let s1 = db.put(K, b"v1").unwrap();
        assert!(s1 > s0);

        // A loads `S = s1` and reads the version it pinned.
        go.send(()).unwrap();
        let got = a.join().unwrap();
        assert!(
            got == Some(b"v0".to_vec()) || got == Some(b"v1".to_vec()),
            "{mode:?}: A read {got:?}"
        );
        db.set_entry_cache_hook(None);

        for i in 0..3 {
            assert_eq!(
                db.get(K).unwrap(),
                Some(b"v1".to_vec()),
                "{mode:?}: get {i} after the switch read stale"
            );
        }
        // No entry may claim v0 at s1 or later.
        if let Some(e) = db.entry_cache_peek(K) {
            assert!(
                !(e.value.as_deref() == Some(b"v0".as_slice()) && e.as_of >= s1),
                "{mode:?}: a stale entry: {e:?}"
            );
        }
    }
}
