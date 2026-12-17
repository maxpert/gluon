//! Slice 059b §4 test 4 (`the design notes`):
//! no poison only for input corruption. During a `compact_all` step over
//! the clean fixture (`verify_util`), with `SimFs` fault injection
//! (`SimFs::fail_next`):
//!
//! - a write error on an output (its first `append`),
//! - a sync error on an output,
//! - a failure of the manifest edit (the manifest's sync),
//! - an I/O error (not `Corruption`) reading an input,
//!
//! each still poisons: `compact_all` returns the error, every later write
//! is `Poisoned`, and no table is listed bad. And a `Corruption` read from
//! an **output** poisons too: it can be forced. The test's `HookFs`
//! (`bg_util`) flips a bit of each new output's footer trailer when the
//! store first opens it, after its sync (`TableCache::register` verifies
//! an output by reading it back before the manifest edit), so the job's
//! read of its own output fails its checksum.
//!
//! Each case then reopens (faults cleared) and reads the data back: a
//! poisoned job changed nothing durable that recovery cannot use.
//!
//! Not covered: a panic inside the job (§2.1 lists it): no seam injects
//! one without a planted bug.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::Error;
use gluon_storage::fs::{Fs, SimOp};

use bg_util::{Ev, HookFs, is_manifest, is_table};
use isolate_util::{
    assert_fixture_get, bad_numbers, file_name, is_corruption, listed_tables, write_synced,
};
use verify_util::{PAGE, TRAILER, dir, fresh, key, open_rw, opts, rot_in, sim_tables};

/// How the job fails.
#[derive(Debug, Clone, Copy)]
enum Fault {
    OutputAppend,
    OutputSync,
    ManifestEdit,
    InputIo,
    OutputCorrupt,
}

/// A predicate for table files not in `existing`: the job's outputs.
fn new_table(existing: &BTreeSet<String>) -> impl Fn(&Path) -> bool + Send + Sync + 'static {
    let existing = existing.clone();
    move |p: &Path| is_table(p) && !existing.contains(&file_name(p))
}

fn poisoned_by(fault: Fault) {
    let fs = fresh();
    let ctx = format!("test 4, {fault:?}");
    let hook = HookFs::over(&fs);
    let db = {
        let f: Arc<dyn Fs> = hook.clone();
        gluon_storage::Db::open(f, dir(), opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
    };
    // The memtable's WAL replay flushed first, so the job's first table
    // file is an output.
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    let existing = listed_tables(&fs);
    let l1 = sim_tables(&fs)
        .into_iter()
        .find(|t| t.level > 0)
        .expect("test bug: no L1+ table");
    let kind = io::ErrorKind::Other;
    match fault {
        Fault::OutputAppend => {
            fs.fail_next(SimOp::Append, new_table(&existing), kind, 1);
            fs.fail_next(SimOp::Flush, new_table(&existing), kind, 1);
        }
        Fault::OutputSync => {
            fs.fail_next(SimOp::Sync, new_table(&existing), kind, 1);
            fs.fail_next(SimOp::SyncFile, new_table(&existing), kind, 1);
        }
        Fault::ManifestEdit => {
            fs.fail_next(SimOp::Sync, is_manifest, kind, 1);
            fs.fail_next(SimOp::SyncFile, is_manifest, kind, 1);
        }
        Fault::InputIo => {
            let path = l1.path.clone();
            fs.fail_next(SimOp::Read, move |p| p == path, kind, 1);
        }
        Fault::OutputCorrupt => {
            let sim = fs.clone();
            let outputs = new_table(&existing);
            let rotted: Arc<Mutex<BTreeSet<String>>> = Arc::default();
            hook.set_hook(move |ev| {
                if let Ev::Open(p) = ev
                    && outputs(p)
                    && rotted.lock().unwrap().insert(file_name(p))
                {
                    let len = sim.synced_len(p).expect("an output's synced length");
                    let footer = len - PAGE;
                    rot_in(&sim, p, footer + TRAILER.start..footer + TRAILER.end);
                }
                Ok(())
            });
        }
    }
    let r = db.compact_all();
    hook.clear_hook();
    let e = r.expect_err(&format!("{ctx}: compact_all must fail"));
    match fault {
        Fault::OutputCorrupt => {
            assert!(
                is_corruption(&e),
                "{ctx}: want an output's Corruption, got {e:?}"
            )
        }
        _ => {
            assert!(
                fs.faults_fired() >= 1,
                "test bug: {ctx}: no armed fault fired (compact_all: {e})"
            );
            assert!(
                !is_corruption(&e),
                "{ctx}: an injected I/O error became {e:?}"
            );
        }
    }
    let w = write_synced(&db, &[(key(30_000), Some(b"v".to_vec()))]);
    assert!(
        matches!(w, Err(Error::Poisoned)),
        "{ctx}: a {fault:?} failure must poison the store; a write after it returned {w:?} \
         (compact_all: {e})"
    );
    assert!(
        bad_numbers(&db).is_empty(),
        "{ctx}: no input is corrupt, yet bad_tables() lists {:?}",
        db.bad_tables()
    );
    drop(db);
    fs.clear_faults();

    let db = open_rw(&fs);
    for i in [0u64, 2, 2_999, 3_001, 4_001, 5_000, 5_999] {
        assert_fixture_get(&db, i, &format!("{ctx}: reopened"));
    }
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: reopened: close: {e}"));
}

#[test]
fn output_write_error_poisons() {
    poisoned_by(Fault::OutputAppend);
}

#[test]
fn output_sync_error_poisons() {
    poisoned_by(Fault::OutputSync);
}

#[test]
fn manifest_edit_error_poisons() {
    poisoned_by(Fault::ManifestEdit);
}

#[test]
fn input_io_error_poisons() {
    poisoned_by(Fault::InputIo);
}

#[test]
fn output_corruption_poisons() {
    poisoned_by(Fault::OutputCorrupt);
}
