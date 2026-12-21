//! Slice 030, F2 and G11 (`the design notes`):
//! open must treat missing evidence as damage, not as a new store.
//!
//! - **(a)** No `CURRENT`, but a WAL segment holds acked records: open must
//!   refuse with `Corruption` and delete nothing. Today it deletes every
//!   segment and opens an empty store.
//! - **(b)** The manifest says `last_seq > 0`, but no WAL segment covers
//!   the floor and no table holds `last_seq`: open must refuse with
//!   `Corruption` and delete nothing. Today it opens without the data.
//! - Guards (green today, must stay green): an empty directory, or no
//!   files at all, is a new store; so is the leftover of a first open that
//!   died before `CURRENT` existed and acknowledged nothing.
//!
//! Spec ambiguity (reported): the slice says "No `CURRENT` but WAL segments
//! exist: refuse". Read literally, that also refuses the leftovers of a
//! first open cut after it created its WAL segment (step 7) but before
//! `CURRENT` (step 8), which `crash.rs` (reading 7) requires to open as a
//! new store. These tests follow the audit's rule: refuse when a segment
//! holds a record. The guard below pins the first-open case.

mod audit_util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{names, tree, tree_diff};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

const DIR: &str = "/db";

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts())
}

fn wal_dir() -> PathBuf {
    Path::new(DIR).join("wal")
}

fn describe(r: &gluon_storage::Result<Db>, fs: &SimFs) -> String {
    match r {
        Ok(db) => format!(
            "open succeeded; get(k) = {:?}; wal now {:?}",
            db.get(b"k")
                .map(|v| v.map(|v| String::from_utf8_lossy(&v).into_owned())),
            names(fs, &wal_dir())
        ),
        Err(e) => format!("open failed: {e}"),
    }
}

/// Asserts that opening `fs` is `Corruption` and changes no file.
fn refuses_untouched(fs: &SimFs, ctx: &str) {
    let before = tree(fs, Path::new(DIR));
    let r = open(fs);
    let ok = matches!(r, Err(Error::Corruption(_)));
    let what = describe(&r, fs);
    drop(r);
    let after = tree(fs, Path::new(DIR));
    assert!(ok, "{ctx}: open must refuse with Corruption; {what}");
    if let Some(d) = tree_diff(&before, &after) {
        panic!("{ctx}: a refused open changed files: {d}");
    }
}

/// F2 (a): a sync-acked put that is only in the WAL, then `CURRENT` is
/// deleted (and the deletion made durable). Open must refuse and keep the
/// WAL.
#[test]
fn f2a_missing_current_with_acked_wal_records_refuses_and_deletes_nothing() {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    db.write(
        &{
            let mut b = gluon_storage::WriteBatch::new();
            b.put(b"k", b"v");
            b
        },
        true,
    )
    .unwrap();
    drop(db);
    fs.remove(&Path::new(DIR).join("CURRENT")).unwrap();
    fs.sync_dir(Path::new(DIR)).unwrap();
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(1));
    refuses_untouched(&img, "no CURRENT, acked record in the WAL");
}

/// F2 (a), the same with every `MANIFEST-*` gone too: the WAL alone still
/// holds an acked write.
#[test]
fn f2a_missing_current_and_manifest_with_acked_wal_records_refuses() {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    let mut b = gluon_storage::WriteBatch::new();
    b.put(b"k", b"v");
    db.write(&b, true).unwrap();
    drop(db);
    for n in names(&fs, Path::new(DIR)) {
        if n == "CURRENT" || n.starts_with("MANIFEST-") {
            fs.remove(&Path::new(DIR).join(n)).unwrap();
        }
    }
    fs.sync_dir(Path::new(DIR)).unwrap();
    refuses_untouched(&fs, "no CURRENT, no manifest, acked record in the WAL");
}

/// F2 (b): put, reopen (the manifest now records `last_seq = 1` with floor
/// 0), delete every WAL segment, reopen. Open must refuse.
#[test]
fn f2b_manifest_last_seq_without_any_wal_segment_refuses() {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    let mut b = gluon_storage::WriteBatch::new();
    b.put(b"k", b"v");
    db.write(&b, true).unwrap();
    db.close().unwrap();
    let db = open(&fs).unwrap();
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
    db.close().unwrap();
    for n in names(&fs, &wal_dir()) {
        fs.remove(&wal_dir().join(n)).unwrap();
    }
    fs.sync_dir(&wal_dir()).unwrap();
    refuses_untouched(&fs, "manifest last_seq 1, no WAL segment, no table");
}

/// Guard: an empty store directory, or no directory at all, is a new
/// store.
#[test]
fn guard_empty_directory_is_a_new_store() {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    assert_eq!(db.get(b"k").unwrap(), None);
    db.put(b"k", b"v").unwrap();
    drop(db);

    let fs = SimFs::new();
    fs.create_dir_all(Path::new(DIR)).unwrap();
    let db = open(&fs).unwrap();
    db.put(b"k", b"v").unwrap();
}

/// Guard: a first open cut at any op before `CURRENT` exists acknowledged
/// nothing; whatever it left (a manifest, `CURRENT.tmp`, an empty WAL
/// segment) opens as a new store after a process crash or a power loss.
#[test]
fn guard_leftovers_of_a_cut_first_open_are_a_new_store() {
    let probe = SimFs::new();
    drop(open(&probe).unwrap());
    let total = probe.mutating_ops();
    for cut in 0..total {
        for kind in [CrashKind::Process, CrashKind::PowerLoss] {
            let fs = SimFs::new();
            fs.cut_power_after(cut);
            assert!(open(&fs).is_err(), "cut {cut}: the open survived its cut");
            let img = fs.crash(kind, &mut SimRng::new(cut));
            if img.exists(&Path::new(DIR).join("CURRENT")) {
                continue;
            }
            let db = open(&img)
                .unwrap_or_else(|e| panic!("cut {cut} {kind:?}: leftovers of a first open: {e}"));
            assert_eq!(db.get(b"k").unwrap(), None);
            db.put(b"k", b"v")
                .unwrap_or_else(|e| panic!("cut {cut} {kind:?}: not writable: {e}"));
        }
    }
}
