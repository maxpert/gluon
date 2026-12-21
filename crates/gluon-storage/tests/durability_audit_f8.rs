//! Slice 030, F8 (`the design notes`):
//! `move_to_lost` must not move a table into `lost/` on the word of a
//! sync it cannot trust.
//!
//! The fix: "`move_to_lost` syncs through the handle that wrote the file,
//! if one is open. Otherwise it syncs, then stats, and on error leaves the
//! file in place and fails open." Open's strays have no writer open, so
//! open takes the second branch.
//!
//! - A failed `sync_file` of a stray: open fails, the stray stays in place,
//!   nothing is in `lost/`; with the fault gone the next open moves it.
//!   (Green today: a pin.)
//! - A failed stat of a stray after its sync: the same. `Fs` has no stat
//!   call, so a stat is an `Fs::open` of the file (and a length or footer
//!   read through it); the test fails the stray's `Open` and every `Read`
//!   of it. Red today: open never stats the stray, so it moves it.
//!
//! Spec ambiguity (reported): "stats" is not defined (length? footer
//! check?), nor what is compared. The test only requires that a stray that
//! cannot be opened or read after its sync is not moved.

mod audit_util;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{is_table, names, tree, tree_diff};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Options};

const DIR: &str = "/db";

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.l0_compaction_trigger = 8;
    o.background = Background::Manual;
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts())
}

/// A store with one flushed table, plus a stray table: a flush whose
/// manifest edit never got written (the process died at the manifest
/// append), so the table is synced and named but unreferenced. Returns the
/// process-crash image and the stray's path.
fn store_with_a_stray() -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    db.put(b"a", b"1").unwrap();
    db.flush().unwrap();
    db.put(b"b", b"2").unwrap();
    let before: Vec<String> = names(&fs, Path::new(DIR));
    let manifest = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST-"))
    };
    // The flush's edit fails to reach the manifest: append fails.
    fs.fail_next(SimOp::Append, manifest, io::ErrorKind::Other, 1);
    assert!(
        db.flush().is_err(),
        "fixture: the flush must fail at its edit"
    );
    drop(db);
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    let stray: Vec<String> = names(&img, Path::new(DIR))
        .into_iter()
        .filter(|n| is_table(Path::new(n)) && !before.contains(n))
        .collect();
    assert_eq!(stray.len(), 1, "fixture: one stray table, {stray:?}");
    (img, Path::new(DIR).join(&stray[0]))
}

/// Asserts that opening `fs` with `arm` armed fails, leaves the stray in
/// place, moves nothing into `lost/`, changes no store file, and that a
/// later open with no fault moves it.
fn fails_in_place(arm: impl Fn(&SimFs, PathBuf), what: &str) {
    let (fs, stray) = store_with_a_stray();
    let before = tree(&fs, Path::new(DIR));
    arm(&fs, stray.clone());
    let r = open(&fs);
    let fired = fs.faults_fired();
    let moved = names(&fs, &Path::new(DIR).join("lost"));
    let in_place = fs.exists(&stray);
    let ok = r.is_err();
    drop(r);
    fs.clear_faults();
    assert!(
        ok && in_place && moved.is_empty(),
        "{what}: open must fail and leave the stray in place; open {}, \
         faults fired {fired}, stray in place {in_place}, lost/ {moved:?}",
        if ok { "failed" } else { "succeeded" }
    );
    let after = tree(&fs, Path::new(DIR));
    let stray_kept = before.get(&stray) == after.get(&stray);
    assert!(
        stray_kept,
        "{what}: the stray changed: {:?}",
        tree_diff(&before, &after)
    );

    let db = open(&fs).unwrap_or_else(|e| panic!("{what}: open with no fault: {e}"));
    assert_eq!(db.get(b"a").unwrap().as_deref(), Some(&b"1"[..]));
    assert_eq!(db.lost_files().len(), 1, "{what}: the next open moves it");
}

/// Pin: a stray whose sync fails is not moved, and open fails.
#[test]
fn f8_failed_sync_of_a_stray_fails_open_and_moves_nothing() {
    fails_in_place(
        |fs, stray| {
            fs.fail_next(
                SimOp::SyncFile,
                move |p| p == stray,
                io::ErrorKind::Other,
                1,
            )
        },
        "sync_file EIO",
    );
}

/// F8: a stray that cannot be stat'ed after its sync (its open and reads
/// fail) is not moved, and open fails.
#[test]
fn f8_failed_stat_of_a_stray_fails_open_and_moves_nothing() {
    fails_in_place(
        |fs, stray| {
            let s2 = stray.clone();
            fs.fail_next(
                SimOp::Open,
                move |p| p == stray,
                io::ErrorKind::Other,
                u64::MAX,
            );
            fs.fail_next(
                SimOp::Read,
                move |p| p == s2,
                io::ErrorKind::Other,
                u64::MAX,
            );
        },
        "stat EIO",
    );
}
