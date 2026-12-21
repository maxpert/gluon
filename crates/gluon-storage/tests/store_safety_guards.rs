//! Slice 026, acceptance 4: regression guards for the garbage rules the
//! slice must not change. All green on main.
//!
//! - Manifests other than the installed one are deleted at open, not
//!   moved to `lost+found`.
//! - `CURRENT.tmp` is deleted, not moved.
//! - WAL segments off the chain (garbage at or above the floor, or below
//!   it) and stray `.seal` files are deleted, not moved: the WAL chain
//!   decides them.
//! - A failed open (here: a referenced table is missing) deletes and moves
//!   nothing, orphan tables included.
//!
//! Each runs over `SimFs` and `StdFs`. None calls `Db::lost_found` (a stub
//! on main): each checks the directories instead.

mod store_safety_util;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::manifest::recover;
use gluon_storage::{Db, Error, Options};
use store_safety_util::*;

fn opts() -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 3 << 10;
        o.wal_segment_bytes = 2 << 10;
        o.block_bytes = 256;
        o.table_bytes = 3 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 12 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = Background::Inline;
        o
    }
}

/// A closed store with tables, several WAL segments and a few flushes;
/// returns the model.
fn build(fs: &Arc<dyn Fs>, d: &Path) -> Model {
    let mut rng = SimRng::new(0x26_7000);
    let u = universe();
    let mut m = Model::new();
    let db = Db::open(Arc::clone(fs), d, opts()).unwrap();
    for i in 0..250 {
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, i % 11 == 0).unwrap();
        m = after;
        if i == 120 {
            db.flush().unwrap();
        }
    }
    db.sync_wal().unwrap();
    db.close().unwrap();
    m
}

/// An unused number below the largest one in use, and one above all.
fn unused(fs: &dyn Fs, d: &Path) -> (u64, u64) {
    let used = used_numbers(fs, d);
    let low = (1..).find(|n| !used.contains(n)).unwrap();
    (low, used.last().unwrap() + 1000)
}

fn names(fs: &dyn Fs, d: &Path) -> Vec<String> {
    fs.list(d).unwrap()
}

fn check_nothing_in_lost_found(fs: &dyn Fs, d: &Path, planted: &[String], ctx: &str) {
    let lf = lost_found_files(fs, d);
    for n in planted {
        assert!(
            !lf.contains_key(n),
            "{ctx}: {n} was moved to lost+found; its rule is unchanged (delete)"
        );
    }
}

fn old_manifests_and_current_tmp_are_deleted(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let m = build(&fs, d);
    let (low, high) = unused(&*fs, d);
    let cur = current_manifest(&*fs, d);
    let cur_bytes = fs.read_all(&cur).unwrap();
    let planted = vec![
        format!("MANIFEST-{low:016x}"),
        format!("MANIFEST-{high:016x}"),
        "CURRENT.tmp".to_owned(),
    ];
    // An older copy of the installed manifest, a junk one, a stale tmp.
    plant(&*fs, &d.join(&planted[0]), &cur_bytes);
    plant(&*fs, &d.join(&planted[1]), b"junk manifest");
    plant(&*fs, &d.join(&planted[2]), b"MANIFEST-0000000000000001\n");
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    assert_db_eq(&db, &m, &universe(), ctx);
    let after = names(&*fs, d);
    for n in &planted {
        assert!(!after.contains(n), "{ctx}: {n} survived open");
    }
    let manifests: Vec<&String> = after
        .iter()
        .filter(|n| n.starts_with("MANIFEST-"))
        .collect();
    assert_eq!(
        manifests.len(),
        1,
        "{ctx}: one manifest after open: {after:?}"
    );
    assert_eq!(
        d.join(manifests[0]),
        current_manifest(&*fs, d),
        "{ctx}: the manifest left is the installed one"
    );
    check_nothing_in_lost_found(&*fs, d, &planted, ctx);
    db.close().unwrap();
}

#[test]
fn guard_old_manifests_and_current_tmp_are_deleted_not_moved_sim() {
    let sim = SimFs::new();
    old_manifests_and_current_tmp_are_deleted(Arc::new(sim), Path::new("/db"), "SimFs");
}

#[test]
fn guard_old_manifests_and_current_tmp_are_deleted_not_moved_std() {
    let t = TempDir::new("guard-manifests");
    old_manifests_and_current_tmp_are_deleted(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}

fn wal_garbage_is_deleted(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let m = build(&fs, d);
    let wal = d.join("wal");
    let floor = recover(&fs, d).unwrap().log_number;
    let (low, high) = unused(&*fs, d);
    let mut planted = vec![
        // Above every segment, with a bad header: garbage at the tail end.
        format!("{high:016x}.log"),
        // A stray seal.
        format!("{high:016x}.seal"),
        format!("{low:016x}.seal"),
    ];
    if low < floor {
        // Below the floor: off the chain.
        planted.push(format!("{low:016x}.log"));
    }
    for n in &planted {
        plant(&*fs, &wal.join(n), b"not a WAL segment");
    }
    let before_chain: Vec<String> = names(&*fs, &wal)
        .into_iter()
        .filter(|n| !planted.contains(n))
        .collect();
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    assert_db_eq(&db, &m, &universe(), ctx);
    let after = names(&*fs, &wal);
    for n in &planted {
        assert!(!after.contains(n), "{ctx}: wal/{n} survived open");
    }
    assert!(
        after.iter().all(|n| n.ends_with(".log")),
        "{ctx}: only segments are left in wal/: {after:?}"
    );
    assert!(
        !before_chain.is_empty(),
        "{ctx}: the store had a WAL chain before the open"
    );
    check_nothing_in_lost_found(&*fs, d, &planted, ctx);
    assert!(
        !fs.exists(&wal.join(LOST_DIR)),
        "{ctx}: no lost+found for WAL segments"
    );
    db.close().unwrap();
}

#[test]
fn guard_wal_garbage_is_deleted_not_moved_sim() {
    let sim = SimFs::new();
    wal_garbage_is_deleted(Arc::new(sim), Path::new("/db"), "SimFs");
}

#[test]
fn guard_wal_garbage_is_deleted_not_moved_std() {
    let t = TempDir::new("guard-wal");
    wal_garbage_is_deleted(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}

fn failed_open_changes_nothing(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    build(&fs, d);
    let state = recover(&fs, d).unwrap();
    let victim = state
        .levels
        .iter()
        .flatten()
        .next()
        .expect("the store has a table")
        .number;
    fs.remove(&d.join(table_name(victim))).unwrap();
    fs.sync_dir(d).unwrap();
    plant(&*fs, &d.join(table_name(0x7fff_0000)), b"orphan");
    plant(&*fs, &d.join("CURRENT.tmp"), b"stale");
    let before = tree(&*fs, d);
    let r = Db::open(Arc::clone(&fs), d, opts());
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{ctx}: a missing referenced table: {:?}",
        r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
    );
    drop(r);
    let after = tree(&*fs, d);
    assert!(
        after == before,
        "{ctx}: a failed open changed the store: {}",
        tree_diff(&before, &after)
    );
}

#[test]
fn guard_failed_open_deletes_and_moves_nothing_sim() {
    let sim = SimFs::new();
    failed_open_changes_nothing(Arc::new(sim), Path::new("/db"), "SimFs");
}

#[test]
fn guard_failed_open_deletes_and_moves_nothing_std() {
    let t = TempDir::new("guard-failed-open");
    failed_open_changes_nothing(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}
