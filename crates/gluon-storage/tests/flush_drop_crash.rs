//! Power loss mid-flush, with a snapshot live and hot overwrites: the synced
//! data and the order of syncs must survive every cut.
//!
//! # The model
//!
//! As in `crash.rs`: `states[0]` is the store when a cycle begins and
//! `states[i]` the state after the i-th attempted write. After a crash and
//! reopen the store must equal `states[k]` for some `lo <= k <= hi`: `lo`
//! is the last acknowledged durable point (a synced write, or a `flush()`
//! that returned `Ok`), `hi` the last attempted write. When the cycle ends
//! in a `Process` crash only, every acknowledged write survives: `k >=
//! acked`. The newest version of each key wins: the states are the model.
//! Snapshots do not survive a crash, so after it only the latest view is
//! checked. The first write after the reopen gets a seq above every write
//! of `states[..=k]`.
//!
//! # A cycle
//!
//! 1. Open, and flush what the WAL replayed, so that the session's flushes
//!    can be checked exactly against the versions the session wrote.
//! 2. Random ops, mostly writes over a few hot keys (overwrites, deletes,
//!    batches that write one key twice), snapshots taken and released,
//!    snapshot reads (checked against the state the snapshot saw), and
//!    flushes and compactions that complete. Each completed flush's table
//!    is checked against the drop rule at the live `oldest`
//!    (`flush_drop_util::check_table`).
//! 3. Hot overwrites with a snapshot live, then one flush with a planned
//!    fault:
//!    - power cut by the hook at the k-th append to the flush's table, at
//!      its sync, at the directory sync after it, at the manifest edit's
//!      append, at the edit's sync, or at the first WAL segment removal
//!      after the edit;
//!    - power cut after a random number of mutating operations from the
//!      flush's start;
//!    - none: the flush completes, then a few more writes.
//! 4. A power loss, a process crash, or a process crash then a power loss
//!    of its image; reopen and check.
//!
//! The aimed cuts at or after the manifest append also check the order of the
//! hook's log: the flush's table was synced, then the store directory, before
//! the edit was appended; and the edit was synced before any WAL segment was
//! removed.
//!
//! Modes rotate by seed: `Manual`, `Inline`, `Threads` (where the flush
//! runs on the worker and `flush()` returns its error).
//!
//! In `Threads`, `flush()` returns once its edit is installed, and the worker
//! then deletes the WAL segments the flush made unneeded. The faulty flush
//! starts after the previous flush's deletions, and is looked at after its
//! own (`Run::settle`): a cut by count strikes the same operation in every
//! run of a seed. A cut in those deletions comes after a flush that returned
//! `Ok`, so that flush's table is checked and its writes must survive.
//!
//! With 20 or more seeds every fault kind must occur, and the completed
//! flushes must have dropped versions in total.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 100), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`),
//! all off by default, honoured:
//!
//! - `tears`: zero extension on power loss, partial process writes and
//!   counted `create_dir_all`;
//! - `open-cut`: a reopen may be cut anywhere in the open, crashed and
//!   retried (`audit_util::cut_opens`); a reopen after a cut open no
//!   longer counts as after process crashes only;
//! - `reorder`, `stale`, `torn-sector`: device models on every `SimFs` of
//!   the run.
//!
//! Every reopen is paranoid, as the store's default, and a refusal of a torn or
//! stale unsynced WAL tail fails the seed: the log's synced-length watermark
//! tells such a tail from damage by proof.
//!
//! Not honoured: `evict`: no sync fails in this suite, so a process image
//! never holds a lost write to evict (its firing counter stays 0).
//!
//! Not honoured: `faults`, `rot`, `full`. The suite's faults are aimed power
//! cuts inside one flush, checked through the hook's log; a one-off fault of
//! any op kind, a flipped bit or a full disk needs the oracles `crash.rs` and
//! `table_cache_crash.rs` carry for the same flush path.

mod audit_util;
mod bg_util;
mod flush_drop_util;
mod rdel_e2e_util;

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bg_util::{Ev, HookFs, is_log, is_manifest, is_table, log_files, wait_until};
use flush_drop_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Error, Options, Snapshot, WriteBatch};

const DIR: &str = "/db";
const CYCLES: u32 = 4;
const SEEDS_FOR_COUNTERS: usize = 20;

fn dir() -> &'static Path {
    Path::new(DIR)
}

fn mode_of(seed: u64) -> Background {
    match seed % 3 {
        0 => Background::Manual,
        1 => Background::Inline,
        _ => Background::Threads,
    }
}

fn options(seed: u64) -> Options {
    let mut r = SimRng::new(seed ^ 0x0022_C4A5);
    {
        let mut o = Options::plain();
        // Only `flush()` seals: the memtable never fills by itself.
        o.memtable_bytes = 8 << 20;
        o.wal_segment_bytes = if r.chance(1, 2) {
            1024 + r.below(4096)
        } else {
            64 << 20
        };
        let _ = 64 + r.below(512) as usize; // keeps the draws after it
        o.table_bytes = 1024 + r.below(4096);
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 4 << 30;
        o.level_base_bytes = 1 << 40;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = if r.chance(1, 2) { 0 } else { 32 << 10 };
        o.background = mode_of(seed);
        o.max_imms = 8;
        o
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    TableAppend(u64),
    TableSync,
    DirSync,
    ManifestAppend,
    ManifestSync,
    WalRemove,
    Ops(u64),
    None,
}

impl Plan {
    fn index(self) -> usize {
        match self {
            Plan::TableAppend(_) => 0,
            Plan::TableSync => 1,
            Plan::DirSync => 2,
            Plan::ManifestAppend => 3,
            Plan::ManifestSync => 4,
            Plan::WalRemove => 5,
            Plan::Ops(_) => 6,
            Plan::None => 7,
        }
    }
}

const PLAN_NAMES: [&str; 8] = [
    "table append",
    "table sync",
    "dir sync",
    "manifest append",
    "manifest sync",
    "wal remove",
    "ops",
    "none",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    PowerLoss,
    Process,
    ProcessThenPowerLoss,
}

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    plans: [u64; 8],
    /// Aimed cuts that the flush reached (each one must).
    aimed_hit: u64,
    /// `Ops` cuts that landed inside the flush.
    ops_in_flush: u64,
    ends: [u64; 3],
    flushes_checked: u64,
    versions_flushed: u64,
    versions_dropped: u64,
    snapshot_reads: u64,
    /// Completed flushes whose table broke the drop rule.
    rule_violations: u64,
}

impl Counters {
    fn add(&mut self, o: &Counters) {
        for i in 0..8 {
            self.plans[i] += o.plans[i];
        }
        for i in 0..3 {
            self.ends[i] += o.ends[i];
        }
        self.aimed_hit += o.aimed_hit;
        self.ops_in_flush += o.ops_in_flush;
        self.flushes_checked += o.flushes_checked;
        self.versions_flushed += o.versions_flushed;
        self.versions_dropped += o.versions_dropped;
        self.snapshot_reads += o.snapshot_reads;
        self.rule_violations += o.rule_violations;
    }
}

type Log = Arc<Mutex<Vec<(&'static str, PathBuf)>>>;

fn ev_name(ev: &Ev<'_>) -> &'static str {
    match ev {
        Ev::Create(_) => "create",
        Ev::Append { .. } => "append",
        Ev::Sync(_) => "sync",
        Ev::Open(_) => "open",
        Ev::Read { .. } => "read",
        Ev::Rename(..) => "rename",
        Ev::Remove(_) => "remove",
        Ev::SyncDir(_) => "sync_dir",
        Ev::SyncFile(_) => "sync_file",
    }
}

struct Run {
    seed: u64,
    rng: SimRng,
    u: Vec<Vec<u8>>,
    sim: SimFs,
    fs: Arc<HookFs>,
    raw: Arc<dyn Fs>,
    db: Option<Db>,
    states: Vec<Model>,
    /// `seqs[i]`: the largest seq returned by a write up to `states[i]`.
    seqs: Vec<Seq>,
    lo: usize,
    acked: usize,
    snaps: Vec<(Snapshot, usize)>,
    /// The versions written this session, for exact table checks.
    h: History,
    flushed_upto: Seq,
    /// The WAL segment the last completed flush's seal began: that flush
    /// deletes every older one.
    wal_floor: PathBuf,
    known: BTreeSet<u64>,
    cycle: u32,
    trail: Vec<String>,
    c: Counters,
    first_violation: Option<String>,
    /// The opt-in knobs.
    knobs: audit_util::Knobs,
}

impl Run {
    fn new(seed: u64) -> Run {
        let knobs = audit_util::Knobs::from_env();
        let sim = knobs.sim();
        let fs = HookFs::over(&sim);
        Run {
            knobs,
            seed,
            rng: SimRng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x0022),
            u: universe(),
            raw: Arc::new(sim.clone()),
            sim,
            fs,
            db: None,
            states: vec![Model::new()],
            seqs: vec![0],
            lo: 0,
            acked: 0,
            snaps: Vec::new(),
            h: History::default(),
            flushed_upto: 0,
            wal_floor: PathBuf::new(),
            known: BTreeSet::new(),
            cycle: 0,
            trail: Vec::new(),
            c: Counters::default(),
            first_violation: None,
        }
    }

    fn ctx(&self) -> String {
        let n = self.trail.len();
        format!(
            "{:?} seed {} (GLUON_CRASH_SEED={}), cycle {} (lo {}, hi {}; recent: {})",
            mode_of(self.seed),
            self.seed,
            self.seed,
            self.cycle,
            self.lo,
            self.states.len() - 1,
            self.trail[n.saturating_sub(10)..].join(", ")
        )
    }

    fn note(&mut self, s: impl Into<String>) {
        self.trail.push(s.into());
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("open")
    }

    fn current(&self) -> &Model {
        self.states.last().unwrap()
    }

    fn oldest(&self) -> Seq {
        let last = *self.seqs.last().unwrap();
        self.snaps
            .iter()
            .map(|(s, _)| s.seq())
            .min()
            .map_or(last, |s| s.min(last))
    }

    // -- open ---------------------------------------------------------------

    /// Opens the store (after a crash: its image) and checks it against the
    /// model; then flushes what was replayed and starts a session.
    fn open_and_check(&mut self, only_process_crashes: bool) {
        // `open-cut`: the open may be cut anywhere and crashed
        // (perhaps by a power loss) before it is retried.
        let o = options(self.seed);
        let mut img = self.sim.clone();
        let cuts = audit_util::cut_opens(&self.knobs, &mut img, &mut self.rng, |f| {
            Db::open(Arc::new(f.clone()), dir(), o.clone())
        });
        if cuts > 0 {
            self.note(format!("{cuts} cut opens"));
            self.sim = img;
            self.fs = HookFs::over(&self.sim);
            self.raw = Arc::new(self.sim.clone());
        }
        let only_process_crashes = only_process_crashes && cuts == 0;
        // Paranoid: an unsynced WAL tail must never be refused.
        let db = Db::open(
            self.fs.clone(),
            dir(),
            audit_util::paranoid(o.clone(), true),
        )
        .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx()));
        let got = db
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{}: scan after reopen: {e}", self.ctx()));
        let hi = self.states.len() - 1;
        let lo = if only_process_crashes {
            self.lo.max(self.acked)
        } else {
            self.lo
        };
        let k = (lo..=hi)
            .find(|&k| pairs_of(&self.states[k]) == got)
            .unwrap_or_else(|| {
                let want = pairs_of(&self.states[hi]);
                panic!(
                    "{}: recovered store is no state in {lo}..={hi} (vs newest: {})",
                    self.ctx(),
                    diff(&got, &want)
                )
            });
        for key in &self.u {
            assert_eq!(
                db.get(key).unwrap().as_ref(),
                self.states[k].get(key),
                "{}: get {} after reopen (state {k})",
                self.ctx(),
                show(key)
            );
        }
        // The next seq is above every write the recovered state holds.
        let floor = self.seqs[k];
        let model = self.states[k].clone();
        self.states = vec![model];
        self.seqs = vec![floor];
        self.lo = 0;
        self.acked = 0;
        self.db = Some(db);
        let probe = self.u[0].clone();
        let v = b"probe".to_vec();
        let s = self
            .db()
            .put(&probe, &v)
            .unwrap_or_else(|e| panic!("{}: first write after reopen: {e}", self.ctx()));
        assert!(
            s > floor,
            "{}: first seq {s} after reopen is not above {floor}, the last seq of the \
             recovered state",
            self.ctx()
        );
        let mut m = self.current().clone();
        m.insert(probe, v);
        self.states.push(m);
        self.seqs.push(s);
        // Flush what was replayed (and the probe): the session's own
        // flushes are then checked exactly.
        self.flush()
            .unwrap_or_else(|e| panic!("{}: flush after reopen: {e}", self.ctx()));
        self.lo = self.states.len() - 1;
        self.acked = self.lo;
        self.h = History::default();
        self.flushed_upto = s;
        self.known = l0_metas(&self.raw, dir())
            .iter()
            .map(|m| m.number)
            .collect();
    }

    // -- ops ----------------------------------------------------------------

    /// A write over the hot keys mostly. Returns false if it failed.
    fn write(&mut self, sync: bool) -> bool {
        let (ops, batch) = if self.rng.chance(1, 4) {
            // One key twice in one batch: the first op is shadowed.
            let k = self.u[self.rng.below(HOT as u64) as usize].clone();
            let mut b = WriteBatch::new();
            let (v1, v2) = (rand_value(&mut self.rng), rand_value(&mut self.rng));
            b.put(&k, &v1);
            let second = if self.rng.chance(1, 3) {
                b.delete(&k);
                None
            } else {
                b.put(&k, &v2);
                Some(v2)
            };
            (vec![(k.clone(), Some(v1)), (k, second)], b)
        } else {
            rand_batch(&mut self.rng, &self.u, 3)
        };
        self.note(format!("write {} sync={sync}", ops.len()));
        let mut after = self.current().clone();
        for (k, v) in &ops {
            match v {
                Some(v) => after.insert(k.clone(), v.clone()),
                None => after.remove(k),
            };
        }
        match self.db().write(&batch, sync) {
            Ok(s) => {
                self.h.record_batch(&ops, s);
                self.states.push(after);
                self.seqs.push(s);
                self.acked = self.states.len() - 1;
                if sync {
                    self.lo = self.acked;
                }
                true
            }
            Err(Error::Poisoned) => false,
            Err(e) => {
                assert!(
                    self.sim.is_powered_off(),
                    "{}: write failed with power on: {e}",
                    self.ctx()
                );
                // Attempted: it may be durable.
                self.states.push(after);
                let top = *self.seqs.last().unwrap();
                self.seqs.push(top);
                false
            }
        }
    }

    fn take_snapshot(&mut self) {
        if self.snaps.len() < 4 {
            self.note("snapshot");
            let s = self.db().snapshot();
            self.snaps.push((s, self.states.len() - 1));
        }
    }

    fn snapshot_reads(&mut self) {
        for (snap, idx) in &self.snaps {
            let m = &self.states[*idx];
            let got = self
                .db()
                .scan_at(snap, b"", None, usize::MAX)
                .unwrap_or_else(|e| panic!("{}: scan_at: {e}", self.ctx()));
            if got != pairs_of(m) {
                panic!(
                    "{}: snapshot at {} (state {idx}): {}",
                    self.ctx(),
                    snap.seq(),
                    diff(&got, &pairs_of(m))
                );
            }
            for k in &self.u {
                assert_eq!(
                    self.db().get_at(snap, k).unwrap().as_ref(),
                    m.get(k),
                    "{}: get_at {} at {}",
                    self.ctx(),
                    show(k),
                    snap.seq()
                );
            }
            self.c.snapshot_reads += 1;
        }
    }

    fn flush(&mut self) -> gluon_storage::Result<()> {
        self.db().flush()?;
        // Only this thread writes, so the newest segment is the seal's.
        self.wal_floor = log_files(&self.sim.fork())
            .into_iter()
            .max()
            .expect("a WAL segment");
        Ok(())
    }

    /// Waits until the worker has made the last completed flush's WAL
    /// deletions, or a power cut stopped it. Then no thread but this one
    /// uses the file system.
    fn settle(&self) {
        let done = || {
            // In this order: a deletion is pending from the moment its
            // segment is gone until the directory's sync.
            let gone = log_files(&self.sim.fork())
                .iter()
                .all(|p| *p >= self.wal_floor);
            let pending = self.sim.pending_dir_ops();
            self.sim.is_powered_off()
                || (gone && !pending.iter().any(|op| op.starts_with("remove /db/wal/")))
        };
        assert!(
            wait_until(Duration::from_secs(60), done),
            "{}: the flush's WAL deletions never ended",
            self.ctx()
        );
    }

    /// A flush that must complete; its table is checked exactly.
    fn flush_checked(&mut self) {
        self.note("flush");
        let oldest = self.oldest();
        self.flush()
            .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx()));
        self.lo = self.states.len() - 1;
        self.check_new_tables(oldest);
        self.snapshot_reads();
    }

    /// Checks the tables of the flush that returned `Ok`, in a copy of the
    /// files: they can be read after a power cut too.
    fn check_new_tables(&mut self, oldest: Seq) {
        let now: Arc<dyn Fs> = Arc::new(self.sim.fork());
        let mut new: Vec<_> = l0_metas(&now, dir())
            .into_iter()
            .filter(|m| !self.known.contains(&m.number))
            .collect();
        new.sort_by_key(|m| m.number);
        for m in new {
            self.known.insert(m.number);
            let ctx = format!("{}, table {}", self.ctx(), m.number);
            let versions = self.h.versions_in(self.flushed_upto, m.max_seq);
            let entries = table_entries(&now, dir(), m.number);
            // Recorded, not raised: the crash checks still run to the end,
            // and the test fails on the first violation after all seeds.
            let dropped = match table_against_rule(&entries, &versions, oldest) {
                Ok(d) => d,
                Err(p) => {
                    self.c.rule_violations += 1;
                    self.first_violation.get_or_insert(format!("{ctx}: {p}"));
                    versions.len().saturating_sub(entries.len())
                }
            };
            self.c.flushes_checked += 1;
            self.c.versions_flushed += versions.len() as u64;
            self.c.versions_dropped += dropped as u64;
            self.flushed_upto = m.max_seq;
        }
    }

    fn random_ops(&mut self, n: u64) {
        for _ in 0..n {
            match self.rng.below(100) {
                0..=59 => {
                    let sync = self.rng.chance(1, 5);
                    assert!(self.write(sync), "{}: write failed", self.ctx());
                }
                60..=69 => self.take_snapshot(),
                70..=76 => {
                    if !self.snaps.is_empty() {
                        self.note("drop snapshot");
                        let i = self.rng.below(self.snaps.len() as u64) as usize;
                        self.snaps.remove(i);
                    }
                }
                77..=84 => self.snapshot_reads(),
                85..=93 => self.flush_checked(),
                _ => {
                    self.note("compact");
                    self.db()
                        .compact()
                        .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx()));
                    self.known.clear();
                    self.snapshot_reads();
                }
            }
        }
    }

    // -- the fault ----------------------------------------------------------

    fn pick_plan(&mut self) -> Plan {
        match self.rng.below(16) {
            0..=2 => Plan::TableAppend(self.rng.below(6)),
            3 => Plan::TableSync,
            4 => Plan::DirSync,
            5..=6 => Plan::ManifestAppend,
            7 => Plan::ManifestSync,
            8..=9 => Plan::WalRemove,
            10..=13 => Plan::Ops(self.rng.below(24)),
            _ => Plan::None,
        }
    }

    /// Hot overwrites with a snapshot live in the middle, then the planned
    /// flush. Returns whether power is off.
    fn faulty_flush(&mut self) -> bool {
        let n = 8 + self.rng.below(40);
        let at = self.rng.below(n);
        for i in 0..n {
            if i == at {
                self.take_snapshot();
            }
            let sync = self.rng.chance(1, 6);
            assert!(self.write(sync), "{}: write failed", self.ctx());
        }
        if self.snaps.is_empty() {
            self.take_snapshot();
        }
        let plan = self.pick_plan();
        self.c.plans[plan.index()] += 1;
        self.note(format!("flush with {plan:?}"));
        let oldest = self.oldest();
        self.settle();
        let log: Log = Arc::default();
        let fired = Arc::new(AtomicBool::new(false));
        let appends = Arc::new(AtomicU64::new(0));
        let armed = Arc::new(AtomicBool::new(false));
        {
            let (log, fired, appends, armed, sim) = (
                Arc::clone(&log),
                Arc::clone(&fired),
                Arc::clone(&appends),
                Arc::clone(&armed),
                self.sim.clone(),
            );
            self.fs.set_hook(move |ev| {
                if fired.load(Ordering::SeqCst) {
                    return Ok(());
                }
                log.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((ev_name(ev), ev.path().to_path_buf()));
                // A table created after the seal is the flush's.
                if matches!(ev, Ev::Create(p) if is_table(p)) {
                    armed.store(true, Ordering::SeqCst);
                }
                let flushing = armed.load(Ordering::SeqCst);
                let cut = match plan {
                    Plan::TableAppend(k) => {
                        flushing
                            && matches!(ev, Ev::Append { path, .. } if is_table(path))
                            && appends.fetch_add(1, Ordering::SeqCst) == k
                    }
                    Plan::TableSync => flushing && matches!(ev, Ev::Sync(p) if is_table(p)),
                    Plan::DirSync => flushing && matches!(ev, Ev::SyncDir(p) if *p == dir()),
                    Plan::ManifestAppend => {
                        flushing && matches!(ev, Ev::Append { path, .. } if is_manifest(path))
                    }
                    Plan::ManifestSync => flushing && matches!(ev, Ev::Sync(p) if is_manifest(p)),
                    Plan::WalRemove => flushing && matches!(ev, Ev::Remove(p) if is_log(p)),
                    Plan::Ops(_) | Plan::None => false,
                };
                if cut {
                    fired.store(true, Ordering::SeqCst);
                    sim.cut_power();
                }
                Ok(())
            });
        }
        if let Plan::Ops(k) = plan {
            self.sim.cut_power_after(k);
        }
        let ops_before = self.sim.mutating_ops();
        let r = self.flush();
        self.settle();
        self.fs.clear_hook();
        let log = log.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let aimed = !matches!(plan, Plan::Ops(_) | Plan::None);
        if aimed {
            if !fired.load(Ordering::SeqCst) {
                // A flush with fewer table appends than `k` never reaches
                // its cut: only allowed for `TableAppend`.
                assert!(
                    matches!(plan, Plan::TableAppend(_)),
                    "{}: the flush never reached its cut ({plan:?}): {r:?}; log {log:?}",
                    self.ctx()
                );
            } else {
                self.c.aimed_hit += 1;
                assert!(
                    self.sim.is_powered_off(),
                    "{}: power is on after the cut",
                    self.ctx()
                );
                // In `Threads`, `flush()` may return once the edit is
                // installed, before the worker's WAL removal fails.
                let may_return_ok =
                    plan == Plan::WalRemove && mode_of(self.seed) == Background::Threads;
                assert!(
                    r.is_err() || may_return_ok,
                    "{}: the flush returned Ok after the cut: {r:?}",
                    self.ctx()
                );
            }
            if matches!(
                plan,
                Plan::ManifestAppend | Plan::ManifestSync | Plan::WalRemove
            ) {
                self.assert_rule_3(&log, plan);
            }
        }
        match r {
            Ok(()) => {
                self.lo = self.states.len() - 1;
                self.check_new_tables(oldest);
                if !self.sim.is_powered_off() {
                    self.snapshot_reads();
                    // A few more writes, maybe cut by `Ops`.
                    for _ in 0..self.rng.below(6) {
                        let sync = self.rng.chance(1, 3);
                        if !self.write(sync) {
                            break;
                        }
                    }
                }
            }
            Err(e) => {
                assert!(
                    self.sim.is_powered_off(),
                    "{}: flush failed with power on: {e}",
                    self.ctx()
                );
                if matches!(plan, Plan::Ops(_)) && self.sim.mutating_ops() > ops_before {
                    self.c.ops_in_flush += 1;
                }
            }
        }
        self.sim.is_powered_off()
    }

    /// Rule 3 in the log of a flush cut at or after its manifest append.
    fn assert_rule_3(&self, log: &[(&'static str, PathBuf)], plan: Plan) {
        let pos = |f: &dyn Fn(&(&'static str, PathBuf)) -> bool| log.iter().position(f);
        let Some(created) = pos(&|(k, p)| *k == "create" && is_table(p)) else {
            panic!(
                "{}: {plan:?}: the flush created no table: {log:?}",
                self.ctx()
            );
        };
        let table = log[created].1.clone();
        let Some(edit) = pos(&|(k, p)| *k == "append" && is_manifest(p)) else {
            panic!("{}: {plan:?}: no manifest append: {log:?}", self.ctx());
        };
        let synced = pos(&|(k, p)| *k == "sync" && *p == table)
            .unwrap_or_else(|| panic!("{}: table never synced: {log:?}", self.ctx()));
        assert!(
            synced < edit,
            "{}: table synced after the edit: {log:?}",
            self.ctx()
        );
        let dir_synced = log[synced..edit]
            .iter()
            .any(|(k, p)| *k == "sync_dir" && p.as_path() == dir());
        assert!(
            dir_synced,
            "{}: the store directory was not synced between the table sync and the edit: \
             {log:?}",
            self.ctx()
        );
        // The flush's own WAL deletions come after its table's creation; the
        // hook's `armed` uses the same boundary. See `tests/flush_wal_tail.rs`
        // for a flush that starts before the previous one's deletions.
        let removed = log[created..]
            .iter()
            .position(|(k, p)| *k == "remove" && is_log(p))
            .map(|i| i + created);
        if let Some(removed) = removed {
            let edit_synced = log[edit..removed]
                .iter()
                .any(|(k, p)| *k == "sync" && is_manifest(p));
            assert!(
                edit_synced,
                "{}: a WAL segment was removed before the edit was synced: {log:?}",
                self.ctx()
            );
        }
    }

    fn crash(&mut self) -> bool {
        let end = match self.rng.below(3) {
            0 => End::PowerLoss,
            1 => End::Process,
            _ => End::ProcessThenPowerLoss,
        };
        self.note(format!("crash {end:?}"));
        self.c.ends[end as usize] += 1;
        self.snaps.clear();
        let image = match end {
            End::PowerLoss => self.sim.crash(CrashKind::PowerLoss, &mut self.rng),
            End::Process => self.sim.crash(CrashKind::Process, &mut self.rng),
            End::ProcessThenPowerLoss => self
                .sim
                .crash(CrashKind::Process, &mut self.rng)
                .crash(CrashKind::PowerLoss, &mut self.rng),
        };
        self.db = None;
        self.sim = image;
        self.fs = HookFs::over(&self.sim);
        self.raw = Arc::new(self.sim.clone());
        end == End::Process
    }

    fn run(mut self) -> (Counters, Option<String>) {
        self.open_and_check(true);
        for cycle in 0..CYCLES {
            self.cycle = cycle;
            let n = 10 + self.rng.below(50);
            self.random_ops(n);
            self.faulty_flush();
            let only_process = self.crash();
            self.open_and_check(only_process);
        }
        (self.c, self.first_violation)
    }
}

fn pairs_of(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

#[test]
fn power_loss_mid_flush_with_a_snapshot_and_hot_overwrites() {
    let seeds = seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 100);
    let mut total = Counters::default();
    let mut first_violation = None;
    for &seed in &seeds {
        match catch_unwind(AssertUnwindSafe(|| Run::new(seed).run())) {
            Ok((c, v)) => {
                total.add(&c);
                if first_violation.is_none() {
                    first_violation =
                        v.map(|v| format!("seed {seed} (GLUON_CRASH_SEED={seed}): {v}"));
                }
            }
            Err(p) => panic!(
                "seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{} seeds: {total:?}", seeds.len(),);
    // How often each knob changed something.
    eprintln!(
        "flush_drop_crash: knob firings: {}",
        audit_util::knob_firings()
    );
    if seeds.len() >= SEEDS_FOR_COUNTERS {
        for (i, n) in total.plans.iter().enumerate() {
            assert!(
                *n > 0,
                "no cycle used the plan {:?}: {total:?}",
                PLAN_NAMES[i]
            );
        }
        assert!(total.aimed_hit > 0, "no aimed cut fired: {total:?}");
        assert!(
            total.ops_in_flush > 0,
            "no op-count cut landed in a flush: {total:?}"
        );
        for (i, n) in total.ends.iter().enumerate() {
            assert!(*n > 0, "no cycle ended in {i}: {total:?}");
        }
        assert!(total.snapshot_reads > 0, "no snapshot was read: {total:?}");
    }
    assert!(total.flushes_checked > 0, "no flush completed: {total:?}");
    if let Some(v) = first_violation {
        panic!(
            "{} of {} completed flushes broke the drop rule; the first: {v}",
            total.rule_violations, total.flushes_checked
        );
    }
    assert!(
        total.versions_dropped > 0,
        "the completed flushes dropped no version ({} versions in {} flushes): {total:?}",
        total.versions_flushed,
        total.flushes_checked
    );
}

// ---------------------------------------------------------------------------
// Range deletes (the cases live in `rdel_e2e_util::crash_cases`). Seeds:
// `GLUON_CRASH_SEEDS` (default 20), `GLUON_CRASH_SEED=n`.

/// A snapshot live across a range delete; pruning at flush and at compaction.
#[test]
fn range_deletes_snapshot_across_range_delete() {
    rdel_e2e_util::crash_cases::snapshot_across_range_delete();
}

// ---------------------------------------------------------------------------
// Garbage collection by range deletes in compactions (the cases live in
// `rdel_gc_util/crash_cases.rs`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

#[path = "rdel_gc_util/crash_cases.rs"]
mod rdel_gc_crash;

/// A snapshot across a range delete keeps its versions through a
/// garbage-collecting compaction; once it is released, a cut lands inside the
/// compaction that drops them.
#[test]
fn range_deletes_gc_snapshot_then_release_gc() {
    rdel_gc_crash::snapshot_then_release_gc();
}
