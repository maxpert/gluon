//! Slice 040 (G3c), acceptance 3: crashes in the v2 write path, on
//! `SimFs`.
//!
//! Each seed runs `CYCLES` crash and recover cycles on one `SimFs`
//! timeline (`Background::Inline`, `sync_writes`, so every acknowledged
//! write is durable). A cycle draws a plan: puts of values of 0, 100, 600,
//! 5,000 and 70,000 bytes (at least one of each class: inline, run and
//! large at the default `C` = 512) and deletes, then a **target**: a flush,
//! or a compaction of L0 tables that hold large values. Both write a large
//! region.
//!
//! The plan first runs on a fork of the image (`SimFs::fork`) through a
//! logging `Fs` that records every mutating operation with the
//! `SimFs::mutating_ops` count before it: this gives the target's window
//! of operations, and the position of each table write, table sync,
//! directory sync and manifest append in it (the run is deterministic, so
//! the real run does the same operations; nonces may differ, sizes do
//! not). The dry run also checks that the target wrote a table v2 with a
//! large region.
//!
//! Then the plan runs on the real image with power cut inside the target:
//!
//! - `Anywhere`: after a uniform number of the window's operations;
//! - `BeforeEdit`: at a manifest append that follows a table's sync in the
//!   window, so the table is written and synced but its `AddTable2` edit
//!   never lands (a crash between a table write and its edit);
//! - `BeforeDirSync`: at the store directory's sync that follows a table's
//!   sync (the table's bytes are synced, its directory entry is not).
//!
//! The image is a `PowerLoss` or a `Process` crash. Recovery must open,
//! and then every key reads back as the model has it through `get`,
//! `multi_get` and a full `scan`, and every live table is a table v2 under
//! the manifest's identity. Nonces are not assumed unique across crashes:
//! `SimFs::nonce` restarts in every image.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 8), `GLUON_CRASH_SEED=n` replays
//! one; every failure names its seed, cycle, cut mode and cut position.
//! `GLUON_AUDIT_KNOBS` model knobs apply to the file system
//! (`tests/audit_util`).

mod audit_util;
mod g3c_util;
mod rdel_e2e_util;

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use g3c_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Options};

const CYCLES: u32 = 4;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    // Large enough that only the plan's flushes flush.
    o.memtable_bytes = 4 << 20;
    o.wal_segment_bytes = 256 << 10;
    o.table_bytes = 192 << 10;
    // Only the plan's compactions compact.
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.level_base_bytes = 64 << 20;
    o.block_cache_bytes = 256 << 10;
    o.background = Background::Inline;
    o.sync_writes = true;
    o
}

// ---------------------------------------------------------------------------
// A logging Fs

#[derive(Debug, Clone, PartialEq, Eq)]
enum Kind {
    Create,
    Append,
    Flush,
    Sync,
    SyncDir,
    Rename,
    Remove,
}

#[derive(Debug, Clone)]
struct Ev {
    /// `SimFs::mutating_ops` before the operation.
    at: u64,
    kind: Kind,
    path: PathBuf,
}

type Log = Arc<Mutex<Vec<Ev>>>;

#[derive(Debug, Clone)]
struct LogFs {
    sim: SimFs,
    log: Log,
}

impl LogFs {
    fn note(&self, kind: Kind, path: &Path) {
        note(&self.sim, &self.log, kind, path);
    }
}

fn note(sim: &SimFs, log: &Log, kind: Kind, path: &Path) {
    let at = sim.mutating_ops();
    log.lock().unwrap().push(Ev {
        at,
        kind,
        path: path.to_path_buf(),
    });
}

#[derive(Debug)]
struct LogWritable {
    inner: Box<dyn WritableFile>,
    sim: SimFs,
    log: Log,
    path: PathBuf,
}

impl WritableFile for LogWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        note(&self.sim, &self.log, Kind::Append, &self.path);
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        note(&self.sim, &self.log, Kind::Flush, &self.path);
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        note(&self.sim, &self.log, Kind::Sync, &self.path);
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for LogFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.sim.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.sim.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.sim.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.note(Kind::Create, path);
        Ok(Box::new(LogWritable {
            inner: self.sim.create(path)?,
            sim: self.sim.clone(),
            log: Arc::clone(&self.log),
            path: path.to_path_buf(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.sim.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.note(Kind::Rename, to);
        self.sim.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.note(Kind::Remove, path);
        self.sim.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.sim.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.note(Kind::SyncDir, dir);
        self.sim.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.sim.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.note(Kind::Sync, path);
        self.sim.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.sim.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock_existing(path)
    }
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

// ---------------------------------------------------------------------------
// Plans

#[derive(Debug, Clone)]
enum Op {
    Put(Vec<u8>, Vec<u8>),
    Delete(Vec<u8>),
    Flush,
    Compact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    Anywhere,
    BeforeEdit,
    BeforeDirSync,
}

struct Plan {
    ops: Vec<Op>,
    /// Index of the targeted flush or compaction in `ops`.
    target: usize,
}

/// The key of cycle `cycle`'s large value, which no random op touches.
fn big_key(cycle: u32) -> Vec<u8> {
    format!("big-{cycle:03}").into_bytes()
}

fn plan(rng: &mut SimRng, keys: &[Vec<u8>], cycle: u32) -> Plan {
    let mut ops = Vec::new();
    let mut tag = u64::from(cycle) << 20;
    let mut puts = |ops: &mut Vec<Op>, rng: &mut SimRng, n: u64| {
        // One of each class first (the large one under the cycle's own
        // key, so it reaches the target's table), then random lengths.
        for len in VALUE_LENS {
            let k = if len == VALUE_LENS[4] {
                big_key(cycle)
            } else {
                keys[rng.below(keys.len() as u64) as usize].clone()
            };
            tag += 1;
            ops.push(Op::Put(k.clone(), value(&k, tag, len)));
        }
        for _ in 0..n {
            let k = keys[rng.below(keys.len() as u64) as usize].clone();
            tag += 1;
            if rng.chance(1, 5) {
                ops.push(Op::Delete(k));
            } else {
                let len = VALUE_LENS[rng.below(VALUE_LENS.len() as u64) as usize];
                ops.push(Op::Put(k.clone(), value(&k, tag, len)));
            }
        }
    };
    let compact = rng.chance(1, 2);
    let n = 4 + rng.below(12);
    puts(&mut ops, rng, n);
    if compact {
        ops.push(Op::Flush);
        let n = 2 + rng.below(8);
        puts(&mut ops, rng, n);
        ops.push(Op::Flush);
        ops.push(Op::Compact);
    } else {
        ops.push(Op::Flush);
    }
    let target = ops.len() - 1;
    Plan { ops, target }
}

fn exec(db: &Db, op: &Op) -> gluon_storage::Result<()> {
    match op {
        Op::Put(k, v) => db.put(k, v).map(|_| ()),
        Op::Delete(k) => db.delete(k).map(|_| ()),
        Op::Flush => db.flush(),
        Op::Compact => db.compact(),
    }
}

fn apply(m: &mut Model, op: &Op) {
    match op {
        Op::Put(k, v) => {
            m.insert(k.clone(), v.clone());
        }
        Op::Delete(k) => {
            m.remove(k);
        }
        Op::Flush | Op::Compact => {}
    }
}

/// The target's window on a fork of `img`: its operations, relative to the
/// first one. Checks that the target wrote a table v2 with a large region.
fn dry_run(img: &SimFs, p: &Plan, ctx: &str) -> (u64, Vec<Ev>) {
    let sim = img.fork();
    let log: Log = Arc::default();
    let fs: Arc<dyn Fs> = Arc::new(LogFs {
        sim: sim.clone(),
        log: Arc::clone(&log),
    });
    let db = Db::open(Arc::clone(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: dry run: open: {e}"));
    for op in &p.ops[..p.target] {
        exec(&db, op).unwrap_or_else(|e| panic!("{ctx}: dry run: {op:?}: {e}"));
    }
    let start = sim.mutating_ops();
    let first = log.lock().unwrap().len();
    exec(&db, &p.ops[p.target]).unwrap_or_else(|e| panic!("{ctx}: dry run: target: {e}"));
    let end = sim.mutating_ops();
    let evs: Vec<Ev> = log.lock().unwrap()[first..]
        .iter()
        .map(|e| Ev {
            at: e.at - start,
            ..e.clone()
        })
        .collect();
    let ts = assert_store_v2(&fs, &format!("{ctx}: dry run, after the target"));
    assert!(
        ts.iter().any(|t| t.table.footer().large_pages > 0),
        "{ctx}: fixture: no live table has a large region after the target"
    );
    assert!(
        evs.iter()
            .any(|e| is_table(&e.path) && e.kind == Kind::Append),
        "{ctx}: fixture: the target wrote no table"
    );
    drop(db);
    (end - start, evs)
}

/// The cut position for `cut`, relative to the target's first operation:
/// the operation at that position is the first to fail.
fn cut_at(cut: Cut, window: u64, evs: &[Ev], rng: &mut SimRng, ctx: &str) -> u64 {
    let after_table_sync = |pick: &dyn Fn(&Ev) -> bool| -> Vec<u64> {
        let mut synced = false;
        let mut out = Vec::new();
        for e in evs {
            if is_table(&e.path) && e.kind == Kind::Sync {
                synced = true;
            } else if synced && pick(e) {
                out.push(e.at);
                synced = false;
            }
        }
        out
    };
    let cands = match cut {
        Cut::Anywhere => return rng.below(window + 1),
        Cut::BeforeEdit => after_table_sync(&|e| is_manifest(&e.path) && e.kind == Kind::Append),
        Cut::BeforeDirSync => after_table_sync(&|e| e.kind == Kind::SyncDir && e.path == dir()),
    };
    assert!(
        !cands.is_empty(),
        "{ctx}: fixture: no {cut:?} point in the target's operations {evs:?}"
    );
    cands[rng.below(cands.len() as u64) as usize]
}

/// Recovery: the store opens, every key reads as the model has it, and
/// every live table is a table v2.
fn check_recovered(img: &SimFs, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let db = Db::open(Arc::clone(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: recovery open: {e}"));
    check_all(&db, m, keys, ctx);
    assert_store_v2(&fs, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

fn run(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x6733_6363);
    let knobs = audit_util::Knobs::from_env();
    let mut img = knobs.sim();
    let keys = universe(40);
    let checked: Vec<Vec<u8>> = keys
        .iter()
        .cloned()
        .chain((0..CYCLES).map(big_key))
        .collect();
    let mut m = Model::new();
    // Create the store.
    Db::open(Arc::new(img.clone()), dir(), opts())
        .unwrap_or_else(|e| panic!("seed {seed}: create: {e}"))
        .close()
        .unwrap();
    for cycle in 0..CYCLES {
        let p = plan(&mut rng, &keys, cycle);
        let cut = match rng.below(3) {
            0 => Cut::Anywhere,
            1 => Cut::BeforeEdit,
            _ => Cut::BeforeDirSync,
        };
        let kind = if rng.chance(1, 2) {
            CrashKind::PowerLoss
        } else {
            CrashKind::Process
        };
        let what = match p.ops[p.target] {
            Op::Compact => "compaction",
            _ => "flush",
        };
        let base = format!(
            "seed {seed} (replay with GLUON_CRASH_SEED={seed}), cycle {cycle}, {what}, \
             {cut:?}, {kind:?}"
        );
        let (window, evs) = dry_run(&img, &p, &base);
        let n = cut_at(cut, window, &evs, &mut rng, &base);
        let ctx = format!("{base}, cut after {n} of {window} ops");

        let sim = img.clone();
        let r = catch_unwind(AssertUnwindSafe(|| {
            let db = Db::open(Arc::new(sim.clone()), dir(), opts())
                .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            for op in &p.ops[..p.target] {
                exec(&db, op).unwrap_or_else(|e| panic!("{ctx}: {op:?}: {e}"));
                apply(&mut m, op);
            }
            sim.cut_power_after(n);
            let r = exec(&db, &p.ops[p.target]);
            if r.is_ok() && !sim.is_powered_off() {
                sim.take_cut();
            }
            if let Err(e) = &r {
                assert!(
                    sim.is_powered_off(),
                    "{ctx}: the target failed without a power cut: {e}"
                );
            }
            drop(db);
        }));
        if let Err(e) = r {
            panic!("{}", panic_text(&*e));
        }
        img = img.crash(kind, &mut rng);
        check_recovered(&img, &m, &checked, &format!("{ctx}: recovered"));
    }
}

#[test]
fn crashes_in_v2_flushes_and_compactions_recover_every_key() {
    for seed in seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 8) {
        run(seed);
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `g3c_crash`: an entry-free table, cuts between its `sync_dir` and its edit and between the edit and the WAL deletion.
#[test]
fn range_deletes_entry_free_table_cuts() {
    rdel_e2e_util::crash_cases::entry_free_table_cuts();
}

/// Slice 049d §4.8 `g3c_crash`: a tombstone-only table holding the newest sequence, recovered on reopen.
#[test]
fn range_deletes_tombstone_only_table_holds_last_seq() {
    rdel_e2e_util::crash_cases::tombstone_only_table_holds_last_seq();
}
