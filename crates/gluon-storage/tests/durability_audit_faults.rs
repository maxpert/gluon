//! Slice 030, the harness gaps G2, G5, G6 and G10
//! (`the design notes`), as sweeps.
//!
//! - **G2:** EIO or ENOSPC on each op kind, at each occurrence of that
//!   kind during a flush, a compaction (with its manifest install) and an
//!   open. The store poisons (a runtime step) or the open fails cleanly, an
//!   injected failure is never swallowed, no acked write is lost, and the
//!   store reopens: in the same boot, after a power loss right after the
//!   failure, and after a power loss following that same-boot reopen.
//! - **G10:** a read error in open fails the open without deleting, moving
//!   or changing any file.
//! - **G5:** with zero extension on power loss, WAL and manifest tails of
//!   zeros after acked records read as torn tails: every sync-acked write
//!   is kept.
//! - **G6:** with partial process writes, a WAL record split by `kill -9`
//!   reads as a torn tail: every acked write is kept, sync or not.
//!
//! The model: writes put unique keys in order (`w0000`, `w0001`, ...), so a
//! recovered store must hold exactly a prefix `w0..wj` with `j` at least
//! the acked floor.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (power losses per case, default 4; the G5 and
//! G6 sweeps use 16 times as many runs), `GLUON_AUDIT_SEED=s` runs one.

mod audit_util;

use std::io;
use std::path::Path;
use std::sync::Arc;

use audit_util::{
    FaultPlan, Target, check_failed_open, create_dir_before_lock, reserve_len, seeds, tree,
    tree_diff,
};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";

const OPS: [SimOp; 12] = [
    SimOp::Append,
    SimOp::Flush,
    SimOp::Sync,
    SimOp::SyncFile,
    SimOp::SyncDir,
    SimOp::Create,
    SimOp::CreateDir,
    SimOp::Rename,
    SimOp::Remove,
    SimOp::Read,
    SimOp::List,
    SimOp::Open,
];

/// Occurrences of one op kind swept per phase (a table's appends can be
/// many; the first ones and a spread are enough).
const MAX_OCCURRENCE: u64 = 48;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.l0_compaction_trigger = 8;
    o.background = Background::Manual;
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    open_with(fs, &opts())
}

fn open_with(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o.clone())
}

/// [`opts`] with no `RESERVE` (slice 032, `reserve_bytes = Some(0)`).
fn no_reserve() -> Options {
    let mut o = opts();
    o.reserve_bytes = Some(0);
    o
}

fn wkey(i: usize) -> Vec<u8> {
    format!("w{i:04}").into_bytes()
}

fn wval(i: usize) -> Vec<u8> {
    format!("value-{i}-").repeat(3).into_bytes()
}

/// The writes so far: `n` attempted, `acked` returned `Ok`, `durable` the
/// floor of a power loss (sync-acked, flushed or synced).
#[derive(Debug, Clone, Copy, Default)]
struct Log {
    n: usize,
    acked: usize,
    durable: usize,
}

impl Log {
    fn write(&mut self, db: &Db, sync: bool) -> gluon_storage::Result<()> {
        let mut b = WriteBatch::new();
        b.put(&wkey(self.n), &wval(self.n));
        self.n += 1;
        db.write(&b, sync)?;
        self.acked = self.n;
        if sync {
            self.durable = self.n;
        }
        Ok(())
    }

    fn writes(&mut self, db: &Db, count: usize, sync_every: usize) {
        for i in 0..count {
            self.write(db, sync_every > 0 && i % sync_every == sync_every - 1)
                .unwrap();
        }
    }

    fn synced(&mut self) {
        self.durable = self.acked;
    }
}

/// `Err` unless `db` holds exactly a prefix `w0..wj` of the writes with
/// `floor <= j <= log.n`.
fn holds_prefix(db: &Db, log: &Log, floor: usize) -> Result<usize, String> {
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    let j = got.len();
    for (i, (k, v)) in got.iter().enumerate() {
        if *k != wkey(i) || *v != wval(i) {
            return Err(format!(
                "not a prefix: entry {i} is {}",
                String::from_utf8_lossy(k)
            ));
        }
    }
    if j < floor || j > log.n {
        return Err(format!(
            "holds w0..w{j}, want at least {floor} (of {})",
            log.n
        ));
    }
    Ok(j)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Flush,
    Compaction,
    Open,
}

/// A store before the phase: two flushed tables (durable), sync-acked
/// writes, and `sync = false` acked writes on top. For `Open`, closed
/// cleanly.
fn fixture(phase: Phase) -> (SimFs, Option<Db>, Log) {
    fixture_with(phase, &opts())
}

/// [`fixture`] with the options `o`.
fn fixture_with(phase: Phase, o: &Options) -> (SimFs, Option<Db>, Log) {
    let fs = SimFs::new();
    let db = open_with(&fs, o).unwrap();
    let mut log = Log::default();
    for _ in 0..2 {
        log.writes(&db, 30, 0);
        db.flush().unwrap();
        log.synced();
    }
    log.writes(&db, 10, 3);
    log.writes(&db, 5, 0);
    if phase == Phase::Open {
        db.close().unwrap();
        log.synced();
        return (fs, None, log);
    }
    (fs, Some(db), log)
}

/// One G2 case: the `k`-th `op` of the phase fails with `kind`, every open
/// with the options `o`. Returns `None` if the phase has fewer than `k + 1`
/// such ops (the fault never fired), else the failures found.
///
/// Slice 032 (ruling 2, maintainer ruling 3, review round 1 finding 4):
/// an open that runs out of space on a create, an append, a hand-over
/// (`Flush`), a rename or a directory creation releases `RESERVE` and
/// reruns once, so it may return `Ok` over a `StorageFull` on `Append`,
/// `Flush`, `Create`, `Rename` or `CreateDir`, but only if its
/// `RecoveryReport` says `reserve_released`. Every other swallowed fault
/// fails the case.
fn fault_case(
    phase: Phase,
    op: SimOp,
    kind: io::ErrorKind,
    k: u64,
    o: &Options,
) -> Option<Vec<String>> {
    let (fs, db, mut log) = fixture_with(phase, o);
    let ctx = format!(
        "{phase:?} {op:?} #{k} {kind:?} (reserve_bytes {:?})",
        o.reserve_bytes
    );
    let dir = Path::new(DIR);
    // Slice 032 (ruling 3): `RESERVE` before the step, read before the
    // fault is armed (a read could fire it).
    let reserve_before = reserve_len(&fs, dir);
    let skip = std::sync::Mutex::new(k);
    let fired_on = Arc::new(std::sync::Mutex::new(None::<std::path::PathBuf>));
    let record = Arc::clone(&fired_on);
    fs.fail_next(
        op,
        move |p| {
            let mut left = skip.lock().unwrap();
            if *left == 0 {
                *record.lock().unwrap() = Some(p.to_path_buf());
                return true;
            }
            *left -= 1;
            false
        },
        kind,
        1,
    );
    let mut failures = Vec::new();
    // `Ok(true)`: an open that released `RESERVE` and reran.
    let result = match (phase, &db) {
        (Phase::Flush, Some(db)) => db.flush().map(|()| false),
        (Phase::Compaction, Some(db)) => db.compact().map(|()| false),
        _ => open_with(&fs, o).map(|db| db.recovery_report().reserve_released),
    };
    if fs.faults_fired() == 0 {
        fs.clear_faults();
        return None;
    }
    fs.clear_faults();
    let on = fired_on.lock().unwrap().clone();
    // The fault as a plan, for the slice 032 checks (not armed).
    let plan = FaultPlan {
        op,
        target: Target::Any,
        kind,
        skip: k,
    };
    // Review round 1, finding 4: a `StorageFull` from a rename or a
    // directory creation is out of space too; ruling 3: but not a
    // `create_dir` before the lock.
    let reserve_rerun = |released: bool| {
        released
            && kind == io::ErrorKind::StorageFull
            && matches!(
                op,
                SimOp::Append | SimOp::Flush | SimOp::Create | SimOp::Rename | SimOp::CreateDir
            )
            && !create_dir_before_lock(&plan, on.as_deref(), dir)
    };
    match &result {
        Ok(released) if reserve_rerun(*released) => {}
        Ok(released) => failures.push(format!(
            "{ctx}: the injected failure was swallowed (Ok, reserve_released {released})"
        )),
        Err(e) => {
            if phase == Phase::Open
                && let Err(why) = check_failed_open(
                    &plan,
                    on.as_deref(),
                    dir,
                    e,
                    reserve_before,
                    reserve_len(&fs, dir),
                )
            {
                failures.push(format!("{ctx}: {why}"));
            }
            if let Some(db) = &db
                && !matches!(log.write(db, false), Err(Error::Poisoned))
            {
                failures.push(format!("{ctx}: a failed step did not poison"));
            }
        }
    }
    if let (Ok(_), Phase::Flush | Phase::Compaction) = (&result, phase) {
        log.synced();
    }
    drop(db);

    // A power loss right after the failure.
    for &s in &seeds(4) {
        let img = fs.fork().crash(CrashKind::PowerLoss, &mut SimRng::new(s));
        match open_with(&img, o) {
            Ok(db) => {
                if let Err(e) = holds_prefix(&db, &log, log.durable) {
                    failures.push(format!("{ctx}, power loss seed {s}: {e}"));
                }
            }
            Err(e) => failures.push(format!("{ctx}, power loss seed {s}: reopen: {e}")),
        }
    }
    // A same-boot reopen (every acked write is readable), then a power loss.
    match open_with(&fs, o) {
        Ok(db) => {
            match holds_prefix(&db, &log, log.acked) {
                Ok(_) => {}
                Err(e) => failures.push(format!("{ctx}, same-boot reopen: {e}")),
            }
            drop(db);
            for &s in &seeds(4) {
                let img = fs.fork().crash(CrashKind::PowerLoss, &mut SimRng::new(s));
                match open_with(&img, o) {
                    Ok(db) => {
                        if let Err(e) = holds_prefix(&db, &log, log.acked) {
                            failures.push(format!(
                                "{ctx}, same-boot reopen then power loss seed {s}: {e}"
                            ));
                        }
                    }
                    Err(e) => failures.push(format!(
                        "{ctx}, same-boot reopen then power loss seed {s}: reopen: {e}"
                    )),
                }
            }
        }
        Err(e) => failures.push(format!("{ctx}, same-boot reopen: {e}")),
    }
    Some(failures)
}

fn sweep(phase: Phase) {
    sweep_with(phase, &opts());
}

/// [`sweep`] with every open of every case under the options `o`.
fn sweep_with(phase: Phase, o: &Options) {
    let mut failures = Vec::new();
    let mut cases = 0;
    for op in OPS {
        for k in 0..MAX_OCCURRENCE {
            let kind = if k % 2 == 0 {
                io::ErrorKind::Other
            } else {
                io::ErrorKind::StorageFull
            };
            match fault_case(phase, op, kind, k, o) {
                None => break,
                Some(f) => {
                    cases += 1;
                    failures.extend(f);
                }
            }
        }
    }
    let r = o.reserve_bytes;
    assert!(
        cases > 10,
        "{phase:?} (reserve_bytes {r:?}): only {cases} fault cases fired"
    );
    assert!(
        failures.is_empty(),
        "{phase:?} (reserve_bytes {r:?}): {} failures over {cases} cases, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(6)]
    );
}

/// G2: every fault in a flush poisons, loses no acked write, and reopens.
#[test]
fn g2_a_fault_anywhere_in_a_flush_poisons_and_recovers() {
    sweep(Phase::Flush);
}

/// G2: every fault in a compaction (and its manifest install) poisons,
/// loses no acked write, and reopens.
#[test]
fn g2_a_fault_anywhere_in_a_compaction_poisons_and_recovers() {
    sweep(Phase::Compaction);
}

/// G2: every fault in an open fails it cleanly, loses nothing, and the
/// store reopens.
///
/// Slice 032 (maintainer ruling 3): with the default options (a
/// `RESERVE`), an open may succeed over a `StorageFull` on an append, a
/// hand-over or a create if it released the reserve and reran
/// ([`fault_case`]). With no reserve (`reserve_bytes = Some(0)`, from the
/// fixture's first open on) every injected fault must fail the open.
#[test]
fn g2_a_fault_anywhere_in_an_open_fails_it_cleanly() {
    sweep(Phase::Open);
    sweep_with(Phase::Open, &no_reserve());
}

/// G10: a read error anywhere in open (the WAL's, the manifest's, a
/// table's; an `Fs::open` or a read) fails the open, and no file is
/// deleted, moved or changed: open reads everything before its first write
/// (step 6), and "any failure before the deletes of step 7 deletes and
/// moves nothing of the old store" (`Db::open` docs).
///
/// A `list` error is left to the G2 open sweep: open lists again in step
/// 9, after step 8 installed its manifest, where a failure may leave the
/// new manifest in place (it is recoverable, which G2 checks).
#[test]
fn g10_a_read_error_in_open_fails_it_and_changes_nothing() {
    let mut failures = Vec::new();
    let mut cases = 0;
    for op in [SimOp::Read, SimOp::Open] {
        for k in 0..MAX_OCCURRENCE {
            let (fs, _, log) = fixture(Phase::Open);
            let before = tree(&fs, Path::new(DIR));
            let skip = std::sync::Mutex::new(k);
            fs.fail_next(
                op,
                move |_| {
                    let mut left = skip.lock().unwrap();
                    if *left == 0 {
                        return true;
                    }
                    *left -= 1;
                    false
                },
                io::ErrorKind::Other,
                1,
            );
            let r = open(&fs);
            if fs.faults_fired() == 0 {
                break;
            }
            cases += 1;
            fs.clear_faults();
            let ctx = format!("{op:?} #{k}");
            if r.is_ok() {
                failures.push(format!("{ctx}: open succeeded over a read error"));
            }
            drop(r);
            let after = tree(&fs, Path::new(DIR));
            let removed_or_changed: Vec<String> = before
                .iter()
                .filter(|(p, b)| after.get(*p) != Some(*b))
                .map(|(p, _)| p.display().to_string())
                .collect();
            if !removed_or_changed.is_empty() {
                failures.push(format!(
                    "{ctx}: a failed open removed or changed {removed_or_changed:?} ({})",
                    tree_diff(&before, &after).unwrap_or_default()
                ));
            }
            match open(&fs) {
                Ok(db) => {
                    if let Err(e) = holds_prefix(&db, &log, log.acked) {
                        failures.push(format!("{ctx}, reopen: {e}"));
                    }
                }
                Err(e) => failures.push(format!("{ctx}, reopen: {e}")),
            }
        }
    }
    assert!(cases > 5, "only {cases} read faults fired");
    assert!(
        failures.is_empty(),
        "{} failures over {cases} cases, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(6)]
    );
}

/// Small segments and memtables, so that rollovers and flushes (and so
/// manifest edits) are frequent.
fn small() -> Options {
    let mut o = opts();
    o.wal_segment_bytes = 2048;
    o.memtable_bytes = 8 << 10;
    o
}

/// Random writes (sync and not), flushes and `sync_wal` calls on `fs`,
/// with a power cut after `cut` ops. Returns the log.
fn random_session(fs: &SimFs, rng: &mut SimRng, cut: u64) -> Log {
    let mut log = Log::default();
    let Ok(db) = Db::open(Arc::new(fs.clone()), Path::new(DIR), small()) else {
        return log;
    };
    fs.cut_power_after(cut);
    for _ in 0..200 {
        let r = match rng.below(20) {
            0 => db.flush().map(|()| log.synced()),
            1 => db.sync_wal().map(|()| log.synced()),
            n => log.write(&db, n < 6),
        };
        if r.is_err() {
            break;
        }
    }
    log
}

/// G5: with zero extension, a power loss anywhere in a random session
/// (WAL appends, rollovers, flushes and their manifest edits) leaves zero
/// tails that read as torn: every sync-acked write is kept.
#[test]
fn g5_zero_extended_tails_keep_every_sync_acked_write() {
    let mut failures = Vec::new();
    for s in seeds(4)
        .iter()
        .flat_map(|&s| (0..16).map(move |i| s * 16 + i))
    {
        let mut rng = SimRng::new(s ^ 0x0605);
        let fs = SimFs::new();
        fs.set_zero_extend(true);
        let cut = rng.below(400);
        let log = random_session(&fs, &mut rng, cut);
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        match open(&img) {
            Ok(db) => {
                if let Err(e) = holds_prefix(&db, &log, log.durable) {
                    failures.push(format!("seed {s} cut {cut}: {e}"));
                }
            }
            Err(e) => failures.push(format!("seed {s} cut {cut}: reopen: {e}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// G6: with partial process writes, a kill -9 that splits a WAL record
/// keeps every acked write (sync or not), and so does a power loss after
/// the reopen.
#[test]
fn g6_a_wal_record_split_by_a_process_crash_is_a_torn_tail() {
    let mut failures = Vec::new();
    for s in seeds(4)
        .iter()
        .flat_map(|&s| (0..16).map(move |i| s * 16 + i))
    {
        let mut rng = SimRng::new(s ^ 0x0606);
        let fs = SimFs::new();
        fs.set_partial_process_writes(true);
        let cut = rng.below(400);
        let log = random_session(&fs, &mut rng, cut);
        let img = fs.crash(CrashKind::Process, &mut rng);
        match open(&img) {
            Ok(db) => {
                if let Err(e) = holds_prefix(&db, &log, log.acked) {
                    failures.push(format!("seed {s} cut {cut}: {e}"));
                }
            }
            Err(e) => failures.push(format!("seed {s} cut {cut}: reopen: {e}")),
        }
        let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
        match open(&img2) {
            Ok(db) => {
                if let Err(e) = holds_prefix(&db, &log, log.acked) {
                    failures.push(format!("seed {s} cut {cut}, then power loss: {e}"));
                }
            }
            Err(e) => failures.push(format!("seed {s} cut {cut}, then power loss: {e}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
