//! Slice 023 review, finding L1: a background compaction that fails while
//! `compact_all` waits for the compaction slot poisons the store, and
//! `compact_all` must then return an error, not `Ok(())` having done
//! nothing.
//!
//! The waiter wakes from the slot wait with the slot free and the store
//! poisoned at once (`finish_step` releases the claim and sets the poison
//! under one hold of the state lock), so only the poison check after the
//! wait loop can see it: every later pick declines on a poisoned store.
//!
//! Adapted from the reviewer's scratch test. Wall-clock time appears only
//! in hang guards and in the pause that lets `compact_all` reach the slot
//! wait; the passing case does not depend on timing.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_table, wait_until, within};
use compact_all_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Error, Options};

const LONG: Duration = Duration::from_secs(60);

#[test]
fn a_background_failure_while_compact_all_waits_is_reported() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let opts = {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.block_bytes = 256;
        o.table_bytes = 1024;
        // The second flush triggers a background L0 → L1 compaction.
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 10_000;
        o.level_base_bytes = 1 << 30;
        o.level_multiplier = 16;
        o.block_cache_bytes = 0;
        o.background = Background::Threads;
        o.max_imms = 8;
        o
    };
    let db = Arc::new(Db::open(Arc::clone(&fs), dir(), opts).expect("open"));
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let fail = Arc::new(AtomicBool::new(true));
    {
        let (gate, fail) = (Arc::clone(&gate), Arc::clone(&fail));
        // The background compaction's first output create is held, then
        // fails. Nothing else is touched: flushes run on `gluon-flush`.
        hook.set_hook(move |ev| {
            let worker = thread::current().name() == Some("gluon-compact");
            let create = matches!(ev, Ev::Create(p) if is_table(p));
            if worker && create && fail.swap(false, Ordering::SeqCst) {
                gate.pass();
                return Err(io::Error::other("injected by the test"));
            }
            Ok(())
        });
    }

    let u = keys(300);
    for k in &u {
        db.put(k, b"a").expect("put");
    }
    db.flush().expect("flush");
    for k in u.iter().step_by(2) {
        db.put(k, b"b").expect("put");
    }
    db.flush().expect("flush");
    assert!(
        gate.wait_waiters(1, LONG),
        "fixture: no background compaction started: {:?}",
        db.shape()
    );
    for k in u.iter().step_by(5) {
        db.put(k, b"c").expect("put");
    }

    let c = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.compact_all())
    };
    // compact_all's own flush goes on beside the held compaction (L0 then
    // holds three tables); then it waits for the slot.
    assert!(
        wait_until(LONG, || {
            let s = db.shape();
            s.imms == 0 && s.tables.first().copied() == Some(3)
        }),
        "compact_all's flush did not finish: {:?}",
        db.shape()
    );
    let _ = wait_until(Duration::from_millis(300), || c.is_finished());
    assert!(
        !c.is_finished(),
        "compact_all returned while a background compaction held the slot"
    );

    gate.open();
    let r = within("compact_all", LONG, move || {
        c.join().expect("compact_all thread")
    });
    assert!(
        r.is_err(),
        "compact_all returned Ok on a store a background compaction poisoned while it waited: {:?}",
        db.shape()
    );
    assert!(
        matches!(db.put(b"after", b"x"), Err(Error::Poisoned)),
        "the store is not poisoned after the failed background compaction"
    );
    assert!(
        matches!(db.compact_all(), Err(Error::Poisoned)),
        "a second compact_all on the poisoned store is not Poisoned"
    );
}
