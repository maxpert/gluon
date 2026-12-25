//! A repair killed in its merge leaves nothing that a second repair, one that
//! cannot read the manifest, takes for a table of the store.
//!
//! The outputs are cut in key order. The store here has its last writes only
//! in the log, highest key first, so the first output holds the highest seqs.
//! Without a manifest, repair skips the log's records at or below the highest
//! seq a table holds: with that one output left under a table's name, every
//! synced write that only the unwritten outputs would have held was dropped,
//! and the report counted nothing as lost.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::sync::{Arc, Mutex};

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::repair;
use gluon_storage::{Db, WriteBatch};

use bg_util::{Ev, HookFs};
use repair_util::{arc, dir, fill, key, opts, reopen, ropts, run_repair};

/// Log-only keys: 2 MB of values, so several output tables of 512 KiB.
const KEYS: u64 = 4_000;

fn value(i: u64) -> Vec<u8> {
    fill(i, 500)
}

#[test]
fn a_repair_killed_after_its_first_output_loses_no_write() {
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), opts()).expect("open");
    db.put(&key(KEYS), &value(KEYS)).expect("put");
    db.flush().expect("flush");
    let high_to_low: Vec<u64> = (0..KEYS).rev().collect();
    for part in high_to_low.chunks(50) {
        let mut b = WriteBatch::new();
        for &i in part {
            b.put(&key(i), &value(i));
        }
        db.write(&b, true).expect("write");
    }
    db.close().expect("close");

    let mut ro = ropts();
    ro.rebuild_manifest = true;

    // The first run stops as it creates its second output; `image` is the
    // store as a kill at that point leaves it.
    let image: Arc<Mutex<(u32, Option<SimFs>)>> = Arc::default();
    let hook = HookFs::over(&fs);
    let (seen, sim) = (image.clone(), fs.clone());
    hook.set_hook(move |e| {
        if let Ev::Create(p) = *e
            && p.extension().is_some_and(|x| x == "gtb")
        {
            let mut s = seen.lock().unwrap();
            s.0 += 1;
            if s.0 == 2 {
                s.1 = Some(sim.fork());
                return Err(std::io::Error::from_raw_os_error(5));
            }
        }
        Ok(())
    });
    let killed = repair(hook.clone() as Arc<dyn Fs>, dir(), &ro);
    hook.clear_hook();
    assert!(killed.is_err(), "test bug: the first run did not stop");
    let fs = image
        .lock()
        .unwrap()
        .1
        .take()
        .expect("test bug: the repair wrote fewer than two outputs");

    let r = run_repair(&fs, &ro, "the second run");
    assert!(!r.lost(), "the second run lost something: {r:?}");
    let left: Vec<String> = fs
        .list(dir())
        .unwrap()
        .into_iter()
        .filter(|n| n.starts_with("build-"))
        .collect();
    assert!(left.is_empty(), "the killed run's files are left: {left:?}");
    let db = reopen(&fs, "after the second run");
    let gone: Vec<u64> = (0..=KEYS)
        .filter(|&i| db.get(&key(i)).expect("get").as_deref() != Some(&value(i)[..]))
        .collect();
    assert!(
        gone.is_empty(),
        "{} synced keys do not read, first {:?}",
        gone.len(),
        gone.first()
    );
}
