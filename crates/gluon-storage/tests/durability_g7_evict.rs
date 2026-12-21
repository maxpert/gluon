//! Slice 031, red test 3 (G7, `the design notes`):
//! a same-boot reopen after a WAL sync fails with EIO, when the kernel may
//! have evicted the pages the failed sync lost (`SimFs::set_evict`,
//! `SimFs::evict_lost`): each lost write is still cached, reads as zeros,
//! or (at the end of the file) is cut off.
//!
//! Each seed: a store takes sync-acknowledged writes, acknowledged unsynced
//! writes, then a synced write whose WAL sync fails (a `fail_next` fault):
//! the store is poisoned. Then a reopen in the same boot, one of:
//!
//! - **evicted, then opened**: the store is closed, the running file
//!   system evicts, and the open runs on it;
//! - **process crash**: the open runs on a `Process` image, which evicts;
//! - **evicted during the open**: the open runs on the running file system
//!   and the eviction happens at a seeded read of a WAL segment inside it,
//!   for instance between recovery's read of the tail and the seal's.
//!
//! The open either fails cleanly (decision 16: the seal finds the tail no
//! longer reads as recovery read it), and then a second same-boot open
//! succeeds; or it succeeds. A successful open holds every write
//! acknowledged by a successful sync before the failed one, and a prefix of
//! the attempted writes; what it recovered survives a power loss of the
//! reopened store. (Writes acknowledged without a sync before the failed
//! sync may be lost: the failed sync lost them, and eviction makes that
//! visible; reading of the spec, see the slice report.) Then more synced
//! writes, a power loss, and a final reopen that holds every acknowledged
//! write.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default 100 in release, 20 in debug);
//! `GLUON_AUDIT_SEED=s` replays one. Every failure names its seed.

mod audit_util;
mod bg_util;

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use audit_util::seeds;
use bg_util::{Ev, HookFs};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 4 << 10;
    o.block_bytes = 256;
    o.table_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    o
}

fn open_dyn(fs: Arc<dyn Fs>) -> gluon_storage::Result<Db> {
    Db::open(fs, Path::new(DIR), opts())
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    open_dyn(Arc::new(fs.clone()))
}

fn is_log(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
}

fn key(i: usize) -> Vec<u8> {
    format!("key{i:05}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    format!("v{i}-").repeat(1 + i % 37).into_bytes()
}

/// The model: `key(0..attempted)` were attempted in order; `synced` of
/// them were acknowledged by a successful sync.
#[derive(Debug, Clone, Copy, Default)]
struct Model {
    synced: usize,
    attempted: usize,
}

/// Writes `n` more keys, each synced with chance 1/3; stops at the first
/// error (returned).
fn writes(db: &Db, m: &mut Model, n: usize, rng: &mut SimRng) -> gluon_storage::Result<()> {
    for _ in 0..n {
        let i = m.attempted;
        let mut b = WriteBatch::new();
        b.put(&key(i), &value(i));
        let sync = rng.chance(1, 3);
        m.attempted += 1;
        db.write(&b, sync)?;
        if sync {
            m.synced = m.attempted;
        }
    }
    Ok(())
}

/// `Ok(j)` if `db` holds exactly `key(0..j)`, `m.synced <= j <= m.attempted`.
fn check(db: &Db, m: &Model) -> Result<usize, String> {
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    let j = got.len();
    if j < m.synced || j > m.attempted {
        return Err(format!(
            "recovered {j} keys; {} were acknowledged by a sync, {} attempted",
            m.synced, m.attempted
        ));
    }
    for (i, (k, v)) in got.iter().enumerate() {
        if *k != key(i) || *v != value(i) {
            return Err(format!("recovered pair {i} is not key{i:05}: not a prefix"));
        }
    }
    Ok(j)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    EvictedThenOpened,
    ProcessCrash,
    EvictedDuringOpen,
}

/// Opens the store on `fs` in the same boot, evicting at the `at`-th read
/// of a WAL segment the open makes (`None`: no eviction during the open).
fn open_evicting(fs: &SimFs, at: Option<usize>, rng: SimRng) -> gluon_storage::Result<Db> {
    let Some(at) = at else { return open(fs) };
    let hook = HookFs::over(fs);
    let sim = fs.clone();
    let state = Mutex::new((0usize, rng));
    hook.set_hook(move |ev| {
        if let Ev::Read { path, .. } = ev
            && is_log(path)
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            if s.0 == at {
                sim.evict_lost(&mut s.1);
            }
            s.0 += 1;
        }
        Ok(())
    });
    let r = open_dyn(hook.clone());
    hook.clear_hook();
    r
}

/// Reads of WAL segments an open of `fs` makes, counted on a fork.
fn log_reads(fs: &SimFs) -> usize {
    let probe = fs.fork();
    let hook = HookFs::over(&probe);
    let n = Arc::new(Mutex::new(0usize));
    let c = Arc::clone(&n);
    hook.set_hook(move |ev| {
        if let Ev::Read { path, .. } = ev
            && is_log(path)
        {
            *c.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        }
        Ok(())
    });
    drop(open_dyn(hook.clone()));
    n.lock().map_or_else(|e| *e.into_inner(), |g| *g)
}

fn run(seed: u64) -> Result<Shape, String> {
    let mut rng = SimRng::new(seed ^ 0x67_E71C7);
    let fs = SimFs::new();
    fs.set_evict(true);
    let db = open(&fs).map_err(|e| format!("first open: {e}"))?;
    let mut m = Model::default();
    let n = 1 + rng.below(40) as usize;
    writes(&db, &mut m, n, &mut rng).map_err(|e| format!("writes: {e}"))?;
    // Acknowledged unsynced writes, then a synced write whose sync fails.
    for _ in 0..rng.below(6) {
        let i = m.attempted;
        let mut b = WriteBatch::new();
        b.put(&key(i), &value(i));
        m.attempted += 1;
        db.write(&b, false)
            .map_err(|e| format!("unsynced write: {e}"))?;
    }
    fs.fail_next(SimOp::Sync, is_log, io::ErrorKind::Other, 1);
    let i = m.attempted;
    let mut b = WriteBatch::new();
    b.put(&key(i), &value(i));
    m.attempted += 1;
    if db.write(&b, true).is_ok() {
        return Err("a write whose WAL sync failed was acknowledged".into());
    }
    if fs.faults_fired() != 1 {
        return Err("the WAL sync fault did not fire".into());
    }
    drop(db);

    let shape = match rng.below(3) {
        0 => Shape::EvictedThenOpened,
        1 => Shape::ProcessCrash,
        _ => Shape::EvictedDuringOpen,
    };
    let fs = match shape {
        Shape::EvictedThenOpened => {
            fs.evict_lost(&mut rng);
            fs
        }
        Shape::ProcessCrash => fs.crash(CrashKind::Process, &mut rng),
        Shape::EvictedDuringOpen => fs,
    };
    let at = (shape == Shape::EvictedDuringOpen).then(|| {
        let n = log_reads(&fs).max(1);
        rng.below(n as u64) as usize
    });
    let ctx = format!("{shape:?}, eviction at log read {at:?}");
    let db = match open_evicting(&fs, at, SimRng::new(rng.next_u64())) {
        Ok(db) => db,
        Err(first) => {
            // Decision 16: a clean failure; the next same-boot open must
            // recover what is durable.
            open(&fs).map_err(|e| {
                format!("{ctx}: the open failed ({first}), and so did the next one: {e}")
            })?
        }
    };
    let j = check(&db, &m).map_err(|e| format!("{ctx}: same-boot reopen: {e}"))?;
    // What it recovered is durable.
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut rng);
    let db = open(&img).map_err(|e| format!("{ctx}: open after a power loss: {e}"))?;
    let j2 = check(&db, &m).map_err(|e| format!("{ctx}: after a power loss: {e}"))?;
    if j2 != j {
        return Err(format!(
            "{ctx}: the same-boot reopen recovered {j} keys, a power loss then left {j2}"
        ));
    }
    // A second cycle: more writes, a power loss, every acked write.
    let mut m = Model {
        synced: j,
        attempted: j,
    };
    let n = 1 + rng.below(20) as usize;
    writes(&db, &mut m, n, &mut rng).map_err(|e| format!("{ctx}: second-cycle writes: {e}"))?;
    let img = img.crash(CrashKind::PowerLoss, &mut rng);
    drop(db);
    let db = open(&img).map_err(|e| format!("{ctx}: final open: {e}"))?;
    check(&db, &m).map_err(|e| format!("{ctx}: final open: {e}"))?;
    Ok(shape)
}

/// Red test 3: a same-boot reopen after a WAL sync EIO with eviction fails
/// cleanly or recovers a prefix holding every sync-acknowledged write.
#[test]
fn g7_same_boot_reopen_after_wal_sync_eio_with_eviction() {
    let mut failures = Vec::new();
    let mut shapes = [0u32; 3];
    let list = seeds(if cfg!(debug_assertions) { 20 } else { 100 });
    for &s in &list {
        match run(s) {
            Ok(shape) => shapes[shape as usize] += 1,
            Err(e) => failures.push(format!("seed {s}: {e}")),
        }
    }
    eprintln!(
        "g7: {} seeds; evicted then opened {}, process crash {}, evicted during the open {}",
        list.len(),
        shapes[0],
        shapes[1],
        shapes[2]
    );
    assert!(
        failures.is_empty(),
        "{} of {} seeds failed (replay one with GLUON_AUDIT_SEED=n), first: {:#?}",
        failures.len(),
        list.len(),
        &failures[..failures.len().min(4)]
    );
}

/// The eviction the test relies on happens: a process image of a store
/// whose WAL sync failed, with the knob, sometimes reads the lost tail as
/// zeros or shorter, and never without it.
#[test]
fn g7_eviction_reaches_the_wal_tail() {
    let mut changed = 0;
    for seed in 0..32 {
        let fs = SimFs::new();
        fs.set_evict(true);
        let db = open(&fs).expect("open");
        let mut b = WriteBatch::new();
        b.put(b"a", b"1");
        db.write(&b, true).expect("synced write");
        fs.fail_next(SimOp::Sync, is_log, io::ErrorKind::Other, 1);
        let mut b = WriteBatch::new();
        b.put(b"b", &[7u8; 300]);
        assert!(db.write(&b, true).is_err());
        let before = audit_util::tree(&fs, &Path::new(DIR).join("wal"));
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(seed));
        let after = audit_util::tree(&img, &Path::new(DIR).join("wal"));
        changed += u32::from(before != after);
        drop(db);
    }
    assert!(changed > 0, "no process image evicted the lost WAL record");
}
