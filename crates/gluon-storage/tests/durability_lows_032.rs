//! Slice 031, red test 6 and the 032 harness low
//! (`the design notes`): the lows slice 032's
//! follow-up review left.
//!
//! - **The `lost/` buffers are charged.** Open copies a damaged WAL tail
//!   into `lost/` (`copy_file`, a 64 KiB buffer) after comparing it with
//!   the files there of its length (`same_bytes`, two 64 KiB buffers).
//!   Both are charged to the background share of the memory budget, and
//!   so is the `CURRENT` read-back. Shown with the open's peak charge of
//!   that share (`RecoveryReport::background_peak`, new in this slice)
//!   during a copy, and during a comparison that finds the copy already
//!   there. No other open step charges the background share here (no
//!   reserve, no flush).
//! - **A leftover `LOST.tmp` is removed before recovery starts**, next to
//!   `remove_reserve_tmp`: a full-disk open with a leftover `LOST.tmp` and
//!   no reserve succeeds, as removing it frees the room the open needs.
//! - **The 032 harness low.** The `CURRENT` read-back after a rename onto
//!   `CURRENT` that ran out of space can consume an armed `Read` fault on
//!   `CURRENT`; the open then releases `RESERVE`, reruns and succeeds over
//!   the fired fault. `audit_util::read_back_tolerance` accepts exactly
//!   that case (a guard on the harness, not on the engine).

mod audit_util;
mod bg_util;

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use audit_util::{
    FaultPlan, FaultRecord, Target, current_rename_rejections, fill_disk, read_back_tolerance,
    reserve_tolerance,
};
use bg_util::{Ev, HookFs};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";
/// `LOST_CHUNK` in `src/db.rs`: what `lost/` reads and writes at a time.
const LOST_CHUNK: u64 = 64 << 10;

fn opts(paranoid: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 4 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    o.paranoid_checks = paranoid;
    o
}

fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o)
}

fn key(i: usize) -> Vec<u8> {
    format!("key{i:05}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    (0..1000).map(|j| (i * 7 + j) as u8 | 1).collect()
}

/// A store whose single WAL segment holds `n` synced records of about
/// 1 KiB, closed.
fn store(n: usize) -> SimFs {
    let fs = SimFs::new();
    let db = open(&fs, opts(true)).expect("fixture: open");
    for i in 0..n {
        let mut b = WriteBatch::new();
        b.put(&key(i), &value(i));
        db.write(&b, true).expect("fixture: write");
    }
    drop(db);
    fs
}

fn segment(fs: &SimFs) -> std::path::PathBuf {
    let wal = Path::new(DIR).join("wal");
    let name = fs
        .list(&wal)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .max()
        .expect("fixture: a segment");
    wal.join(name)
}

/// A copy of `fs` whose WAL tail has a flipped bit that a non-paranoid
/// open reports as damage (so it copies the tail into `lost/`), and the
/// tail's length. Seeds are tried in order until one is.
fn damaged(fs: &SimFs) -> (SimFs, u64) {
    let seg = segment(fs);
    let len = fs.read_all(&seg).unwrap().len() as u64;
    for s in 0..64 {
        let img = fs.fork();
        img.rot(&mut SimRng::new(s), |p| p == seg)
            .expect("fixture: rot");
        let probe = img.fork();
        if let Ok(db) = open(&probe, opts(false))
            && !db.recovery_report().damaged_wal.is_empty()
        {
            return (img, len);
        }
    }
    panic!("fixture: no rot seed made provable damage");
}

/// Red test 6, first low: the open's copy of a damaged tail into `lost/`
/// is charged to the background share while its buffer is held.
#[test]
fn lost_copy_buffer_is_charged_to_the_background_share() {
    let (img, len) = damaged(&store(150));
    assert!(len > LOST_CHUNK, "fixture: the tail needs a whole chunk");
    let db = open(&img, opts(false)).expect("non-paranoid open");
    let r = db.recovery_report();
    assert_eq!(r.damaged_wal.len(), 1, "the tail was copied into lost/");
    assert!(
        r.background_peak >= LOST_CHUNK,
        "background share peak {} B during the copy of a {len} B tail into lost/; want at least \
         the {LOST_CHUNK} B copy buffer",
        r.background_peak
    );
    assert_eq!(
        db.memory_usage().background.live,
        0,
        "released after the open"
    );
}

/// Red test 6, first low: comparing the tail with a file of its length in
/// `lost/` (`same_bytes`, which finds it the same, so nothing is copied)
/// is charged too.
#[test]
fn lost_compare_buffers_are_charged_to_the_background_share() {
    let (img, len) = damaged(&store(150));
    // The copy an earlier open made and died after: the same bytes, in
    // `lost/`.
    let seg = segment(&img);
    let bytes = img.read_all(&seg).unwrap();
    let lost = Path::new(DIR).join("lost");
    img.create_dir_all(&lost).unwrap();
    img.sync_dir(Path::new(DIR)).unwrap();
    let name = seg.file_name().unwrap();
    let mut f = img.create(&lost.join(name)).unwrap();
    f.append(&bytes).unwrap();
    f.sync().unwrap();
    drop(f);
    img.sync_dir(&lost).unwrap();
    let before = img.list(&lost).unwrap();

    let hook = HookFs::over(&img);
    let compared = Arc::new(Mutex::new(false));
    let c = Arc::clone(&compared);
    let lost_dir = lost.clone();
    hook.set_hook(move |ev| {
        if let Ev::Read { path, .. } = ev
            && path.parent() == Some(lost_dir.as_path())
        {
            *c.lock().unwrap_or_else(|e| e.into_inner()) = true;
        }
        Ok(())
    });
    let db = Db::open(hook.clone(), Path::new(DIR), opts(false)).expect("non-paranoid open");
    hook.clear_hook();
    assert!(
        *compared.lock().unwrap_or_else(|e| e.into_inner()),
        "fixture: the open did not compare with lost/"
    );
    assert_eq!(
        img.list(&lost).unwrap(),
        before,
        "fixture: it found the copy, so made none"
    );
    let r = db.recovery_report();
    assert!(
        r.background_peak >= LOST_CHUNK.min(len),
        "background share peak {} B while comparing a {len} B tail with lost/; want at least \
         a {LOST_CHUNK} B compare buffer",
        r.background_peak
    );
    assert_eq!(
        db.memory_usage().background.live,
        0,
        "released after the open"
    );
}

/// Red test 6, second low: a leftover `LOST.tmp` is removed before the
/// open needs room, so a full-disk open with one and no reserve succeeds.
#[test]
fn leftover_lost_tmp_is_removed_before_recovery_on_a_full_disk() {
    let fs = store(20);
    let tmp = Path::new(DIR).join("LOST.tmp");
    let mut f = fs.create(&tmp).unwrap();
    f.append(&vec![0x5A; 1 << 20]).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(Path::new(DIR)).unwrap();
    assert!(
        !fs.exists(&Path::new(DIR).join("RESERVE")),
        "fixture: no reserve"
    );
    // The disk is full: not one byte free.
    fill_disk(&fs, 1, 0);
    let db = open(&fs, opts(true)).unwrap_or_else(|e| {
        panic!("a full-disk open with a 1 MiB leftover LOST.tmp and no reserve failed: {e:?}")
    });
    assert!(!fs.exists(&tmp), "LOST.tmp is gone");
    for i in 0..20 {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "acked key {i}");
    }
}

/// The 032 harness low, reproduced: a rename onto `CURRENT` runs out of
/// space (the capacity is set below what is held just before it, as a
/// power loss that brings back a removed file can leave it), the read-back
/// of `CURRENT` consumes an armed `Read` fault on `CURRENT`, and the open
/// releases `RESERVE`, reruns and succeeds. Slice 032's rule
/// (`reserve_tolerance`) calls that a swallowed fault;
/// `read_back_tolerance` accepts it, and nothing wider.
#[test]
fn harness_low_read_back_fault_is_tolerated_exactly() {
    let fs = store(10);
    let dir = Path::new(DIR);
    let mut o = opts(true);
    o.reserve_bytes = Some(64 << 10);
    // A first open writes RESERVE.
    drop(open(&fs, o.clone()).expect("fixture: open with a reserve"));
    assert!(fs.exists(&dir.join("RESERVE")), "fixture: a reserve");

    let plan = FaultPlan {
        op: SimOp::Read,
        target: Target::Current,
        kind: io::ErrorKind::Other,
        skip: 0,
    };
    let record: Arc<Mutex<Option<FaultRecord>>> = Arc::new(Mutex::new(None));
    let hook = HookFs::over(&fs);
    let sim = fs.clone();
    let rec = Arc::clone(&record);
    let current = dir.join("CURRENT");
    let stage = Mutex::new(0u8);
    hook.set_hook(move |ev| {
        let mut st = stage.lock().unwrap_or_else(|e| e.into_inner());
        match (*st, ev) {
            (0, Ev::Rename(_, to)) if *to == current => {
                // Out of space for this rename: below what is held after it.
                let freed = sim.read_all(&current).map_or(0, |b| b.len() as u64);
                sim.set_capacity(Some(sim.used_bytes() - freed - 1));
                *rec.lock().unwrap_or_else(|e| e.into_inner()) = Some(plan.arm(&sim, 7));
                *st = 1;
            }
            (1, _) => {
                // The rename has failed: the disk has room again.
                sim.set_capacity(None);
                *st = 2;
            }
            _ => {}
        }
        Ok(())
    });
    let base = current_rename_rejections(&fs, dir);
    let fired_before = fs.faults_fired();
    let db = Db::open(hook.clone(), dir, o).expect("the open reruns and succeeds");
    hook.clear_hook();
    let rejections = current_rename_rejections(&fs, dir) - base;
    assert_eq!(
        rejections, 1,
        "fixture: the rename onto CURRENT ran out of space"
    );
    assert_eq!(
        fs.faults_fired(),
        fired_before + 1,
        "fixture: the read-back fired the fault"
    );
    let fired_on = record
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(FaultRecord::fired_on);
    assert_eq!(fired_on.as_deref(), Some(dir.join("CURRENT").as_path()));
    let report = db.recovery_report();
    assert!(
        report.reserve_released,
        "fixture: the open released RESERVE and reran"
    );
    for i in 0..10 {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "acked key {i}");
    }

    // Slice 032's rule alone calls this a swallowed fault; the low's rule
    // accepts it.
    assert_eq!(
        reserve_tolerance(&plan, fired_on.as_deref(), dir, &report),
        None
    );
    assert!(read_back_tolerance(
        &plan,
        fired_on.as_deref(),
        dir,
        &report,
        rejections
    ));
    // Nothing wider.
    let other = dir.join("MANIFEST-0000000000000001");
    assert!(!read_back_tolerance(
        &plan,
        Some(&other),
        dir,
        &report,
        rejections
    ));
    assert!(!read_back_tolerance(
        &plan,
        fired_on.as_deref(),
        dir,
        &report,
        0
    ));
    let mut not_released = report.clone();
    not_released.reserve_released = false;
    assert!(!read_back_tolerance(
        &plan,
        fired_on.as_deref(),
        dir,
        &not_released,
        rejections
    ));
    let mut sync = plan;
    sync.op = SimOp::Sync;
    assert!(!read_back_tolerance(
        &sync,
        fired_on.as_deref(),
        dir,
        &report,
        rejections
    ));
}
