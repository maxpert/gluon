//! Slice 005, review round 1: regression tests.
//!
//! - M1: every option is checked against every downstream limit at open,
//!   so a bad option is `InvalidArgument` from `Db::open` and never a
//!   poisoned store at the first flush.
//! - L1: one I/O failure anywhere on the flush or compaction path poisons
//!   the store, reads still see every acknowledged write, and a power loss
//!   after it loses none. [`FaultFs`] fails exactly one chosen operation on
//!   a matching path; every other operation goes through to `SimFs`.
//!   Review round 2 adds cases that fail a later call of the same kind (the
//!   second `sync_dir` of `wal/` in a flush, of the store directory in a
//!   compaction) and checks, from the operations seen before the fault,
//!   that it fired at the intended step.
//! - L2: while a flush has sealed the memtable but not installed its table
//!   (here: forever, because the table `create` failed), `get`,
//!   `multi_get`, `scan` and `scan_at` read the sealed memtable.
//! - maintainer ruling on round 1: `Options::max_batch_bytes` bounds a
//!   batch's encoded body. A larger batch is `InvalidArgument` and does not
//!   poison. Review round 2: the option itself is capped at 256 MiB, so
//!   one batch cannot push a flushed table's index block past its `u32`
//!   length (see `MAX_BATCH_BYTES` in `db.rs`).

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Error, Options, WriteBatch};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const DIR: &str = "/db";

fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

fn open_on(fs: Arc<dyn Fs>, opts: Options) -> Result<Db, Error> {
    Db::open(fs, Path::new(DIR), opts)
}

// ---------------------------------------------------------------------------
// M1

/// `block_bytes` above the table builder's limit (1 GiB) is rejected at
/// open, before anything is created. Before the fix, open succeeded and
/// the first flush failed inside `TableBuilder::new` and poisoned the store.
#[test]
fn m1_block_bytes_above_the_builder_limit_is_rejected_at_open() {
    let fs = SimFs::new();
    let opts = {
        let mut o = small();
        o.block_bytes = 2 << 30;
        o
    };
    let r = open_on(Arc::new(fs.clone()), opts);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{:?}", r.err());
    assert!(
        !fs.exists(Path::new(DIR)),
        "a rejected open created the store"
    );
}

/// The other options with a downstream limit, each just past it, are
/// rejected at open too (see the round-1 report for each bound):
/// - `memtable_bytes` and `table_bytes` above 1 GiB: a table's index and
///   filter blocks are framed with `u32` lengths, so table targets stay far
///   below 4 GiB;
/// - `level_base_bytes = 0`, like `level_multiplier = 0`: every level's
///   target would be 0.
#[test]
fn m1_every_option_past_its_limit_is_rejected_at_open() {
    let cases = [
        ("block_bytes", {
            let mut o = small();
            o.block_bytes = (1 << 30) + 1;
            o
        }),
        ("memtable_bytes", {
            let mut o = small();
            o.memtable_bytes = (1 << 30) + 1;
            o
        }),
        ("table_bytes", {
            let mut o = small();
            o.table_bytes = (1 << 30) + 1;
            o
        }),
        ("level_base_bytes", {
            let mut o = small();
            o.level_base_bytes = 0;
            o
        }),
        ("l0_compaction_trigger", {
            let mut o = small();
            o.l0_compaction_trigger = 0;
            o
        }),
        ("level_multiplier", {
            let mut o = small();
            o.level_multiplier = 0;
            o
        }),
    ];
    for (what, opts) in cases {
        let fs = SimFs::new();
        let r = open_on(Arc::new(fs.clone()), opts);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{what}: {:?}",
            r.err()
        );
        assert!(!fs.exists(Path::new(DIR)), "{what}: open created the store");
    }
}

/// Every option exactly at its limit is accepted, and flush and compaction
/// then work: the open-time bounds agree with what the table builder, WAL
/// and compaction accept.
#[test]
fn m1_options_at_their_limits_flush_and_compact() {
    let opts = {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 30;
        o.wal_segment_bytes = 0;
        o.block_bytes = 1 << 30;
        o.table_bytes = 1 << 30;
        o.l0_compaction_trigger = 1;
        o.level_base_bytes = 1;
        o.level_multiplier = 1;
        o.sync_writes = true;
        o.max_batch_bytes = 256 << 20;
        // Slice 012 added this field; it has no limit, so the default.
        o.block_cache_bytes = 8 << 20;
        // Slice 018 added these: inline keeps this test's pre-018
        // behaviour, and 1 is the lower limit of both counts.
        o.background = gluon_storage::db::Background::Inline;
        o.max_imms = 1;
        o.l0_stop_trigger = 1;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    };
    let fs = SimFs::new();
    let db = open_on(Arc::new(fs.clone()), opts.clone()).unwrap();
    for i in 0..50u32 {
        db.put(format!("k{i:03}").as_bytes(), &i.to_le_bytes())
            .unwrap();
    }
    db.flush().unwrap();
    db.delete(b"k007").unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    db.put(b"k100", b"x").unwrap();
    let all = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(all.len(), 50);
    assert_eq!(db.get(b"k007").unwrap(), None);
    drop(db);
    let db = open_on(Arc::new(fs), opts).unwrap();
    assert_eq!(db.get(b"k049").unwrap(), Some(49u32.to_le_bytes().to_vec()));
    assert_eq!(db.get(b"k100").unwrap(), Some(b"x".to_vec()));
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), 50);
}

// ---------------------------------------------------------------------------
// A file system that fails one chosen operation

/// The operations [`FaultFs`] can fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Create,
    Append,
    Sync,
    SyncDir,
    Rename,
    Remove,
}

/// Fail the first `op` on a path `matches` accepts, once.
#[derive(Debug)]
struct Rule {
    op: Op,
    matches: fn(&Path) -> bool,
    /// Matching operations to let through before failing one.
    skip: usize,
    fired: Option<PathBuf>,
    /// Every operation [`FaultFs`] can fail, since arming and before the
    /// fault.
    before: Vec<(Op, PathBuf)>,
}

/// `SimFs` with one armed failure: the `skip + 1`-th operation the rule
/// matches returns an I/O error and does nothing; every other operation,
/// before or after it, goes through.
#[derive(Debug, Clone)]
struct FaultFs {
    inner: SimFs,
    rule: Arc<Mutex<Option<Rule>>>,
}

impl FaultFs {
    fn new(inner: SimFs) -> Self {
        FaultFs {
            inner,
            rule: Arc::new(Mutex::new(None)),
        }
    }

    fn arm(&self, op: Op, matches: fn(&Path) -> bool, skip: usize) {
        *self.rule.lock().unwrap_or_else(PoisonError::into_inner) = Some(Rule {
            op,
            matches,
            skip,
            fired: None,
            before: Vec::new(),
        });
    }

    /// The operations seen after arming and before the fault.
    fn before_fault(&self) -> Vec<(Op, PathBuf)> {
        let rule = self.rule.lock().unwrap_or_else(PoisonError::into_inner);
        rule.as_ref().map(|r| r.before.clone()).unwrap_or_default()
    }

    /// The path the armed failure hit, if it has.
    fn fired(&self) -> Option<PathBuf> {
        let rule = self.rule.lock().unwrap_or_else(PoisonError::into_inner);
        rule.as_ref().and_then(|r| r.fired.clone())
    }

    fn hit(&self, op: Op, path: &Path) -> io::Result<()> {
        let mut rule = self.rule.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(r) = rule.as_mut() else {
            return Ok(());
        };
        if r.fired.is_some() {
            return Ok(());
        }
        if r.op == op && (r.matches)(path) {
            if r.skip > 0 {
                r.skip -= 1;
                r.before.push((op, path.to_path_buf()));
                return Ok(());
            }
            r.fired = Some(path.to_path_buf());
            return Err(io::Error::other(format!(
                "injected {op:?} failure on {}",
                path.display()
            )));
        }
        r.before.push((op, path.to_path_buf()));
        Ok(())
    }
}

#[derive(Debug)]
struct FaultFile {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    fs: FaultFs,
}

impl WritableFile for FaultFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.fs.hit(Op::Append, &self.path)?;
        self.inner.append(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }

    fn sync(&mut self) -> io::Result<()> {
        self.fs.hit(Op::Sync, &self.path)?;
        self.inner.sync()
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for FaultFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.hit(Op::Create, path)?;
        Ok(Box::new(FaultFile {
            inner: self.inner.create(path)?,
            path: path.to_path_buf(),
            fs: self.clone(),
        }))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.hit(Op::Rename, to)?;
        self.inner.rename(from, to)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.hit(Op::Remove, path)?;
        self.inner.remove(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.hit(Op::SyncDir, dir)?;
        self.inner.sync_dir(dir)
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.hit(Op::Sync, path)?;
        self.inner.sync_file(path)
    }

    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

fn is_log(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
}

fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

fn is_store_dir(p: &Path) -> bool {
    p == Path::new(DIR)
}

fn is_wal_dir(p: &Path) -> bool {
    p == Path::new(DIR).join("wal")
}

// ---------------------------------------------------------------------------
// L1

/// Nothing flushes or compacts on its own; small blocks and tables, so
/// tables have several blocks and compaction several outputs. Every write
/// syncs, so every acknowledged write must survive a power loss.
fn fault_opts() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.wal_segment_bytes = 1 << 20;
        o.block_bytes = 128;
        o.table_bytes = 512;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 1 << 30;
        o.level_multiplier = 10;
        o.sync_writes = true;
        o
    }
}

fn key(i: u32) -> Vec<u8> {
    format!("k{i:03}").into_bytes()
}

/// Every key the tests write, and two they never do.
fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..80).map(key).collect();
    u.push(b"after".to_vec());
    u.push(b"absent".to_vec());
    u.push(b"zzz".to_vec());
    u
}

fn put(db: &Db, model: &mut Model, k: &[u8], v: &[u8]) {
    db.put(k, v)
        .unwrap_or_else(|e| panic!("put {}: {e}", String::from_utf8_lossy(k)));
    model.insert(k.to_vec(), v.to_vec());
}

fn del(db: &Db, model: &mut Model, k: &[u8]) {
    db.delete(k)
        .unwrap_or_else(|e| panic!("delete {}: {e}", String::from_utf8_lossy(k)));
    model.remove(k);
}

/// Two L0 tables that overlap (overwrites and deletes across them), and
/// writes in the memtable on top.
fn populate(db: &Db, model: &mut Model) {
    for i in 0..40 {
        put(db, model, &key(i), format!("a{i}").as_bytes());
    }
    db.flush().unwrap();
    for i in 20..60 {
        put(db, model, &key(i), format!("b{i}").as_bytes());
    }
    del(db, model, &key(5));
    del(db, model, &key(25));
    db.flush().unwrap();
    for i in 50..80 {
        put(db, model, &key(i), format!("c{i}").as_bytes());
    }
    del(db, model, &key(30));
    del(db, model, &key(51));
}

/// `get`, `multi_get` and a full `scan` all agree with `model`.
fn check_reads(db: &Db, model: &Model, ctx: &str) {
    let u = universe();
    for k in &u {
        assert_eq!(
            db.get(k).unwrap(),
            model.get(k).cloned(),
            "{ctx}: get {}",
            String::from_utf8_lossy(k)
        );
    }
    let keys: Vec<&[u8]> = u.iter().map(Vec::as_slice).collect();
    let want: Vec<Option<Vec<u8>>> = u.iter().map(|k| model.get(k).cloned()).collect();
    assert_eq!(db.multi_get(&keys).unwrap(), want, "{ctx}: multi_get");
    let all: Vec<(Vec<u8>, Vec<u8>)> = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap(), all, "{ctx}: scan");
}

#[derive(Debug, Clone, Copy)]
enum Step {
    Flush,
    Compact,
}

#[derive(Debug)]
struct Case {
    name: &'static str,
    step: Step,
    op: Op,
    matches: fn(&Path) -> bool,
    /// Matching operations to let through first.
    skip: usize,
    /// An operation that must come before the fault, and one that must not:
    /// together they pin the fault to one step of the protocol.
    after: Pin,
    not_after: Pin,
}

/// An operation kind on a matching path.
type Pin = Option<(Op, fn(&Path) -> bool)>;

/// Fails the first matching operation.
const fn case(name: &'static str, step: Step, op: Op, matches: fn(&Path) -> bool) -> Case {
    Case {
        name,
        step,
        op,
        matches,
        skip: 0,
        after: None,
        not_after: None,
    }
}

/// A case pinned to one step: fails the `skip + 1`-th matching operation,
/// and checks what came before it.
const fn case_at(c: Case, skip: usize, after: Pin, not_after: Pin) -> Case {
    Case {
        skip,
        after,
        not_after,
        ..c
    }
}

const CASES: &[Case] = &[
    // The seven the review asks for.
    case("flush: table create", Step::Flush, Op::Create, is_table),
    case("flush: table append", Step::Flush, Op::Append, is_table),
    case("flush: table sync", Step::Flush, Op::Sync, is_table),
    case(
        "flush: directory sync",
        Step::Flush,
        Op::SyncDir,
        is_store_dir,
    ),
    case(
        "flush: manifest append",
        Step::Flush,
        Op::Append,
        is_manifest,
    ),
    case(
        "compaction: output create",
        Step::Compact,
        Op::Create,
        is_table,
    ),
    case(
        "compaction: input delete",
        Step::Compact,
        Op::Remove,
        is_table,
    ),
    // The other steps of the same two protocols.
    case(
        "flush: WAL rollover create",
        Step::Flush,
        Op::Create,
        is_log,
    ),
    // The rollover's `sync_dir(wal)`, after the new segment's create.
    case_at(
        case(
            "flush: WAL directory sync",
            Step::Flush,
            Op::SyncDir,
            is_wal_dir,
        ),
        0,
        Some((Op::Create, is_log)),
        Some((Op::Remove, is_log)),
    ),
    case("flush: WAL segment delete", Step::Flush, Op::Remove, is_log),
    case(
        "compaction: output append",
        Step::Compact,
        Op::Append,
        is_table,
    ),
    case("compaction: output sync", Step::Compact, Op::Sync, is_table),
    // The outputs' `sync_dir`, before any input is deleted.
    case_at(
        case(
            "compaction: directory sync",
            Step::Compact,
            Op::SyncDir,
            is_store_dir,
        ),
        0,
        Some((Op::Sync, is_table)),
        Some((Op::Remove, is_table)),
    ),
    case(
        "compaction: manifest append",
        Step::Compact,
        Op::Append,
        is_manifest,
    ),
    // Review round 2.
    // Flush step 5: the second `sync_dir(wal)`, after the old segments are
    // deleted.
    case_at(
        case(
            "flush: WAL directory sync after the segment deletes",
            Step::Flush,
            Op::SyncDir,
            is_wal_dir,
        ),
        1,
        Some((Op::Remove, is_log)),
        None,
    ),
    // The compaction's last `sync_dir`, after the inputs are deleted.
    case_at(
        case(
            "compaction: directory sync after the input deletes",
            Step::Compact,
            Op::SyncDir,
            is_store_dir,
        ),
        1,
        Some((Op::Remove, is_table)),
        None,
    ),
    case_at(
        case("flush: manifest sync", Step::Flush, Op::Sync, is_manifest),
        0,
        Some((Op::Append, is_manifest)),
        None,
    ),
    case_at(
        case(
            "compaction: manifest sync",
            Step::Compact,
            Op::Sync,
            is_manifest,
        ),
        0,
        Some((Op::Append, is_manifest)),
        None,
    ),
    // The rollover syncs the old segment before it creates the new one.
    case_at(
        case(
            "flush: old WAL segment sync in the rollover",
            Step::Flush,
            Op::Sync,
            is_log,
        ),
        0,
        None,
        Some((Op::Create, is_log)),
    ),
];

/// Power-loss images per case.
const CRASH_SEEDS: u64 = 4;

fn run_case(c: &Case, seed: u64) {
    let ctx = format!("{} (seed {seed})", c.name);
    let sim = SimFs::new();
    let ffs = FaultFs::new(sim.clone());
    let db = open_on(Arc::new(ffs.clone()), fault_opts()).unwrap();
    let mut model = Model::new();
    populate(&db, &mut model);

    let wal_before = sim.list(&Path::new(DIR).join("wal")).unwrap();
    ffs.arm(c.op, c.matches, c.skip);
    let r = match c.step {
        Step::Flush => db.flush(),
        Step::Compact => db.compact(),
    };
    let hit = ffs.fired();
    assert!(hit.is_some(), "{ctx}: the armed failure never fired");
    let before = ffs.before_fault();
    let seen = |(op, m): (Op, fn(&Path) -> bool)| before.iter().any(|(o, p)| *o == op && m(p));
    if let Some(a) = c.after {
        assert!(seen(a), "{ctx}: fired before any {:?}: {before:?}", a.0);
    }
    if let Some(n) = c.not_after {
        assert!(!seen(n), "{ctx}: fired after a {:?}: {before:?}", n.0);
    }
    if c.op == Op::Sync && hit.as_deref().is_some_and(is_log) {
        // The segment synced is one that existed before the flush.
        let name = hit.as_ref().and_then(|p| p.file_name()).unwrap();
        assert!(
            wal_before.iter().any(|n| name == n.as_str()),
            "{ctx}: synced {hit:?}, not an old segment ({wal_before:?})"
        );
    }
    assert!(
        r.is_err(),
        "{ctx}: {:?} on {hit:?} failed, but the step returned Ok",
        c.op
    );

    // What a caller might do next. Anything acknowledged joins the model:
    // if the store were not poisoned, these would succeed, and a flush
    // could then drop the only copy of a memtable stuck in `imms`.
    let put_after = db.put(b"after", b"1");
    if put_after.is_ok() {
        model.insert(b"after".to_vec(), b"1".to_vec());
    }
    let flush_after = db.flush();
    let compact_after = db.compact();

    check_reads(&db, &model, &format!("{ctx}, before the crash"));

    let image = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
    drop(db);
    let db = open_on(Arc::new(image), fault_opts())
        .unwrap_or_else(|e| panic!("{ctx}: reopen after power loss: {e}"));
    // Every write was a sync write, and none that failed was applied.
    check_reads(&db, &model, &format!("{ctx}, after power loss and reopen"));

    for (what, r) in [
        ("put", put_after.map(|_| ())),
        ("flush", flush_after),
        ("compact", compact_after),
    ] {
        assert!(
            matches!(r, Err(Error::Poisoned)),
            "{ctx}: {what} after the failure: {r:?}, want Poisoned"
        );
    }
}

/// L1: each single failure on the flush or compaction path poisons the
/// store; reads still see every acknowledged write; after a power loss
/// and reopen every acknowledged (sync) write is there.
#[test]
fn l1_one_failure_on_flush_or_compaction_poisons_and_loses_nothing() {
    for c in CASES {
        for seed in 0..CRASH_SEEDS {
            run_case(c, seed);
        }
    }
}

// ---------------------------------------------------------------------------
// L2

/// The pairs of `model` with `start <= key < end`, at most `limit`.
fn range(model: &Model, start: &[u8], end: Option<&[u8]>, limit: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    model
        .iter()
        .filter(|(k, _)| k.as_slice() >= start && end.is_none_or(|e| k.as_slice() < e))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// L2: a flush seals the memtable and then fails to create its table, so
/// the sealed memtable stays in the read view and holds the only copy of
/// its writes in memory. Every read sees it: `get`, `multi_get`, `scan`
/// (bounded and not), and `get_at` and `scan_at` at a snapshot taken
/// before its last writes. Its tombstones hide values in an older table.
#[test]
fn l2_reads_see_the_sealed_memtable_after_its_flush_fails() {
    let sim = SimFs::new();
    let ffs = FaultFs::new(sim.clone());
    let opts = {
        let mut o = fault_opts();
        o.sync_writes = false;
        o
    };
    let db = open_on(Arc::new(ffs.clone()), opts).unwrap();
    let mut model = Model::new();

    // In a table.
    for i in 0..30 {
        put(&db, &mut model, &key(i), format!("t{i}").as_bytes());
    }
    db.flush().unwrap();
    // In the memtable that will be sealed: overwrites and deletes of the
    // table's keys, and new keys.
    for i in 10..40 {
        put(&db, &mut model, &key(i), format!("m{i}").as_bytes());
    }
    del(&db, &mut model, &key(3));
    del(&db, &mut model, &key(15));
    let snap = db.snapshot();
    let at_snap = model.clone();
    for i in 20..45 {
        put(&db, &mut model, &key(i), format!("n{i}").as_bytes());
    }
    del(&db, &mut model, &key(12));
    del(&db, &mut model, &key(21));
    del(&db, &mut model, &key(31));

    ffs.arm(Op::Create, is_table, 0);
    let r = db.flush();
    assert!(
        ffs.fired().is_some(),
        "the table create was never attempted"
    );
    assert!(
        r.is_err(),
        "flush returned Ok though its table create failed"
    );
    assert!(matches!(db.put(b"after", b"1"), Err(Error::Poisoned)));

    check_reads(&db, &model, "sealed memtable");
    for (start, end, limit) in [
        (&b"k010"[..], Some(&b"k035"[..]), 7),
        (b"k000", Some(b"k020"), usize::MAX),
        (b"k025", None, usize::MAX),
        (b"k033", None, 3),
    ] {
        assert_eq!(
            db.scan(start, end, limit).unwrap(),
            range(&model, start, end, limit),
            "scan {:?}..{:?} limit {limit}",
            String::from_utf8_lossy(start),
            end.map(String::from_utf8_lossy)
        );
        assert_eq!(
            db.scan_at(&snap, start, end, limit).unwrap(),
            range(&at_snap, start, end, limit),
            "scan_at {:?}..{:?} limit {limit}",
            String::from_utf8_lossy(start),
            end.map(String::from_utf8_lossy)
        );
    }
    for k in universe() {
        assert_eq!(
            db.get_at(&snap, &k).unwrap(),
            at_snap.get(&k).cloned(),
            "get_at {}",
            String::from_utf8_lossy(&k)
        );
    }
}

// ---------------------------------------------------------------------------
// max_batch_bytes (maintainer ruling on round 1)

/// A batch whose encoded body is over `max_batch_bytes` is
/// `InvalidArgument`, sync or not, changes nothing and does not poison: the
/// next small write succeeds. A batch exactly at the limit is accepted.
#[test]
fn batch_over_max_batch_bytes_is_invalid_and_does_not_poison() {
    let fs = SimFs::new();
    let opts = {
        let mut o = small();
        o.max_batch_bytes = 1024;
        o
    };
    let db = open_on(Arc::new(fs.clone()), opts.clone()).unwrap();
    let mut big = WriteBatch::new();
    big.put(b"big", &[7u8; 2048]);
    assert!(big.encoded_len() > 1024);
    for sync in [false, true] {
        let r = db.write(&big, sync);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "sync {sync}: {r:?}"
        );
    }
    assert_eq!(db.get(b"big").unwrap(), None);

    // Not poisoned: small writes, a sync write, a flush and sync_wal work.
    let mut small_batch = WriteBatch::new();
    small_batch.put(b"k", b"v");
    assert_eq!(db.write(&small_batch, true).unwrap(), 1);
    assert_eq!(db.put(b"m", b"w").unwrap(), 2);
    db.sync_wal().unwrap();
    db.flush().unwrap();

    // Exactly at the limit is accepted.
    let mut n = 1024;
    let at = loop {
        let mut b = WriteBatch::new();
        b.put(b"edge", &vec![1u8; n]);
        if b.encoded_len() <= 1024 {
            break b;
        }
        n -= 1;
    };
    assert_eq!(
        at.encoded_len(),
        1024,
        "no value size gives a 1024-byte body"
    );
    db.write(&at, true).unwrap();

    drop(db);
    let db = open_on(Arc::new(fs), opts).unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
    assert_eq!(db.get(b"m").unwrap(), Some(b"w".to_vec()));
    assert_eq!(db.get(b"edge").unwrap(), Some(vec![1u8; n]));
    assert_eq!(db.get(b"big").unwrap(), None);
}

/// Review round 2: `max_batch_bytes` is capped at 256 MiB (not the WAL's
/// `u32::MAX`), so one batch's index entries cannot push a flushed table's
/// index block past 4 GiB. 256 MiB + 1 and `u32::MAX` are rejected at
/// open, creating nothing; 256 MiB is accepted.
#[test]
fn max_batch_bytes_above_256_mib_is_rejected_at_open() {
    for over in [(256 << 20) + 1, u32::MAX as usize] {
        let fs = SimFs::new();
        let r = open_on(Arc::new(fs.clone()), {
            let mut o = small();
            o.max_batch_bytes = over;
            o
        });
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "max_batch_bytes {over}: {:?}",
            r.err()
        );
        assert!(
            !fs.exists(Path::new(DIR)),
            "max_batch_bytes {over}: a rejected open created the store"
        );
    }

    let fs = SimFs::new();
    let db = open_on(Arc::new(fs), {
        let mut o = small();
        o.max_batch_bytes = 256 << 20;
        o
    })
    .unwrap();
    db.put(b"k", b"v").unwrap();
}

/// Review round 2, item 3: the batch-size check runs before the writer
/// lock and before the make-room flush. With the memtable already at
/// `memtable_bytes`, an oversized batch is `InvalidArgument` and touches
/// nothing: no table, no WAL segment, no file-system operation at all; the
/// store is not poisoned. The next small write then does flush, which
/// shows the memtable was indeed full.
#[test]
fn oversized_batch_is_rejected_before_the_make_room_flush() {
    let fs = SimFs::new();
    let opts = {
        let mut o = small();
        o.memtable_bytes = 512;
        o.wal_segment_bytes = 1 << 20;
        o.l0_compaction_trigger = 64;
        o.max_batch_bytes = 1024;
        o
    };
    let db = open_on(Arc::new(fs.clone()), opts).unwrap();
    db.put(b"full", &[1u8; 900]).unwrap();

    let wal_dir = Path::new(DIR).join("wal");
    let top = fs.list(Path::new(DIR)).unwrap();
    let wal = fs.list(&wal_dir).unwrap();
    let ops = fs.mutating_ops();
    assert!(!top.iter().any(|n| n.ends_with(".gtb")), "{top:?}");

    let mut big = WriteBatch::new();
    big.put(b"big", &[2u8; 2048]);
    for sync in [false, true] {
        let r = db.write(&big, sync);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "sync {sync}: {r:?}"
        );
    }
    assert_eq!(fs.list(Path::new(DIR)).unwrap(), top, "a table was written");
    assert_eq!(fs.list(&wal_dir).unwrap(), wal, "the WAL rolled");
    assert_eq!(
        fs.mutating_ops(),
        ops,
        "the rejected write touched the disk"
    );
    assert_eq!(db.get(b"big").unwrap(), None);

    // Not poisoned, and the memtable was full: this write flushes first.
    db.put(b"k", b"v").unwrap();
    let after = fs.list(Path::new(DIR)).unwrap();
    assert!(
        after.iter().any(|n| n.ends_with(".gtb")),
        "the memtable was not full: {after:?}"
    );
    assert_eq!(db.get(b"full").unwrap(), Some(vec![1u8; 900]));
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
}
