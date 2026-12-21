//! Slice 030, F9 (`the design notes`):
//! compaction's wait for readers of its inputs (`wait_unreferenced`, slice
//! 029) must return on poison and on shutdown. Compaction then leaves its
//! inputs on disk for recovery's rule (a): the next open deletes them,
//! since a synced `RemoveTable` edit names them.
//!
//! - **Poison:** a reader is held inside a `get` on an input table (a
//!   `HookFs` gate on its read), so it pins the old version. A compaction
//!   installs its edit and waits for that reader. A failed WAL sync then
//!   poisons the store: the compaction must return within the timeout,
//!   leaving its inputs in place.
//! - **Shutdown:** a version pinned by `Db::pin_version` (a stub until the
//!   fix: `todo!()`), standing for a long-lived reader that never releases,
//!   holds an input of the worker's compaction. `close` must return within
//!   the timeout.
//!
//! The timeout is a hang guard: the passing case does not depend on it.

mod audit_util;
mod bg_util;

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use audit_util::{is_table, names};
use bg_util::{Ev, Gate, HookFs, OpenOnDrop, l0, wait_until, within};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimOp};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
const HANG: Duration = Duration::from_secs(10);
type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn opts(trigger: usize) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.l0_compaction_trigger = trigger;
    o.background = Background::Threads;
    o
}

fn tables(fs: &SimFs) -> Vec<PathBuf> {
    names(fs, Path::new(DIR))
        .into_iter()
        .map(|n| Path::new(DIR).join(n))
        .filter(|p| is_table(p))
        .collect()
}

/// The file number of the table at `p` (`{number:016x}.gtb`).
fn table_number(p: &Path) -> u64 {
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("a table name");
    u64::from_str_radix(stem, 16).expect("a table number")
}

/// Writes one round of keys and flushes it to an L0 table.
fn round(db: &Db, m: &mut Model, r: u32) {
    for i in (r * 20)..(r * 20 + 40) {
        let k = format!("key{i:04}").into_bytes();
        let v = format!("r{r}-{i}-").repeat(4).into_bytes();
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.flush().unwrap();
}

fn reopen_holds(sim: &SimFs, m: &Model, inputs: &[PathBuf], ctx: &str) {
    let db = Db::open(Arc::new(sim.clone()), Path::new(DIR), opts(8))
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    let got = db.scan(b"", None, usize::MAX).unwrap();
    // The write whose WAL sync failed (`zz`) may come back: a same-boot
    // reopen still reads its bytes. Nothing else may.
    let extra: Vec<&Vec<u8>> = got
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !m.contains_key(*k) && k.as_slice() != b"zz")
        .collect();
    assert!(extra.is_empty(), "{ctx}: unexpected keys {extra:?}");
    for (k, v) in m {
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}");
    }
    for p in inputs {
        assert!(
            !sim.exists(p),
            "{ctx}: rule (a) deletes input {}",
            p.display()
        );
    }
}

/// F9, poison: a compaction waiting on a reader that never releases
/// returns once the store is poisoned, and leaves its inputs.
#[test]
fn f9_compaction_wait_returns_on_poison() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let db = Arc::new(Db::open(hook.clone(), Path::new(DIR), opts(8)).unwrap());
    let mut m = Model::new();
    round(&db, &mut m, 0);
    round(&db, &mut m, 1);
    assert_eq!(l0(&db.shape()), 2, "fixture: two L0 tables");
    let inputs = tables(&sim);
    assert_eq!(inputs.len(), 2);

    // The reader blocks inside its first table read, holding its version.
    let gate = Gate::new();
    let g = Arc::clone(&gate);
    hook.set_hook(move |ev| {
        if let Ev::Read { path, .. } = ev
            && is_table(path)
            && thread::current().name() == Some("f9-reader")
        {
            g.pass();
        }
        Ok(())
    });
    let _open_gate = OpenOnDrop(Arc::clone(&gate));
    let reader = {
        let db = Arc::clone(&db);
        thread::Builder::new()
            .name("f9-reader".into())
            .spawn(move || db.get(b"key0005"))
            .unwrap()
    };
    assert!(
        gate.wait_waiters(1, HANG),
        "fixture: the reader never blocked"
    );

    // The compaction installs its edit, then waits for the reader.
    let (tx, rx) = mpsc::channel();
    {
        let db = Arc::clone(&db);
        thread::spawn(move || {
            let _ = tx.send(db.compact());
        });
    }
    assert!(
        wait_until(HANG, || l0(&db.shape()) == 0),
        "fixture: the compaction never installed"
    );

    // Poison through a failed WAL sync.
    let wal = |p: &Path| p.extension().is_some_and(|e| e == "log");
    sim.fail_next(SimOp::Sync, wal, io::ErrorKind::Other, 1);
    let mut b = WriteBatch::new();
    b.put(b"zz", b"poison");
    assert!(db.write(&b, true).is_err(), "fixture: the WAL sync failed");
    assert!(matches!(db.put(b"zz", b"x"), Err(Error::Poisoned)));

    let r = rx.recv_timeout(HANG);
    assert!(
        r.is_ok(),
        "the compaction did not return within {HANG:?} of the poison while a reader \
         holds its inputs (wait_unreferenced ignores poison)"
    );
    for p in &inputs {
        assert!(
            sim.exists(p),
            "inputs stay for recovery: {} is gone",
            p.display()
        );
    }

    gate.open();
    let got = reader
        .join()
        .unwrap()
        .expect("reads keep working after poison");
    assert_eq!(got.as_ref(), m.get(&b"key0005"[..]));
    hook.clear_hook();
    drop(db);
    reopen_holds(&sim, &m, &inputs, "after poison");
}

/// F9, shutdown: `close` returns while a pinned version holds an input of
/// the worker's compaction.
#[test]
fn f9_compaction_wait_returns_on_shutdown() {
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), Path::new(DIR), opts(2)).unwrap();
    let mut m = Model::new();
    round(&db, &mut m, 0);
    let first = tables(&sim);
    assert_eq!(first.len(), 1, "fixture: one L0 table after round 0");
    let pin = db.pin_version();
    round(&db, &mut m, 1);
    // The inputs: round 0's table and round 1's flush output. The worker
    // may already have created its compaction output, so the tables on
    // disk are not the input set. Neither input is deleted yet (the pin
    // holds round 0's table, and the compaction deletes none before all
    // are unreferenced), and the flush output has the lowest new number:
    // file numbers come from one counter, and the compaction takes its
    // output's number only after the flush installed.
    let flushed = tables(&sim)
        .into_iter()
        .filter(|p| !first.contains(p))
        .min_by_key(|p| table_number(p))
        .expect("fixture: round 1 flushed a table");
    let inputs = vec![first[0].clone(), flushed];
    assert!(
        wait_until(HANG, || l0(&db.shape()) == 0),
        "fixture: the worker's compaction never installed"
    );
    let r = within(
        "close while a pinned version holds a compaction input",
        HANG,
        move || db.close(),
    );
    drop(r);
    for p in &inputs {
        assert!(
            sim.exists(p),
            "inputs stay for recovery: {} is gone",
            p.display()
        );
    }
    drop(pin);
    reopen_holds(&sim, &m, &inputs, "after shutdown");
}
