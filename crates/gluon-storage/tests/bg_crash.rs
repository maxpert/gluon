//! Slice 018, acceptance 4: crashes during background flush and compaction,
//! driven deterministically by `Db::run_background_once` in
//! `Background::Manual` mode over `SimFs` (`bg_util` explains the
//! `HookFs` seam and the `Manual` reading).
//!
//! # The model
//!
//! As in `crash.rs`: `states[0]` is the store at the start of a cycle and
//! `states[i]` the state after the i-th attempted write. After a crash and
//! reopen the store must equal `states[k]` for some `lo <= k <= hi`, where
//! `lo` is the last acknowledged durable point (a synced write or a
//! `sync_wal` that returned `Ok`) and `hi` the last attempted write. A
//! background step changes no logical state: after every step that returns
//! `Ok`, reads still equal the newest state.
//!
//! # Faults
//!
//! Each cycle runs random ops (writes and batches, sync or not, background
//! steps, drains, `sync_wal`, reads, scans, snapshots) and one planned
//! fault:
//!
//! - power cut by the `HookFs` hook at a precise point of one background
//!   step, set up so that only that step is pending:
//!   - a flush, after its table and directory syncs, at the manifest edit;
//!   - a compaction, after its outputs and directory syncs, at the manifest
//!     edit;
//!   - a compaction mid-merge, at the k-th append to an output table;
//!   - a compaction after its edit, at the removal of its first input;
//! - power cut after a random number of operations inside a flush step or
//!   a compaction step;
//! - a write cut while sealed memtables wait for their flush;
//! - a random cut anywhere: at one of the mutating operations the rest of
//!   the cycle makes, as counted on a dry run of the cycle (slice 040
//!   review, L1; `Run::scale_cut`);
//! - every sync failing from just before a flush step;
//! - nothing.
//!
//! The hook-cut steps also check the durability order of rule 3: tables
//! and the directory are synced before the manifest edit, and inputs are
//! removed only after the edit is synced.
//!
//! A cycle ends in a power loss, a process crash, or a process crash and
//! then a power loss of its image; after a sync failure it may instead
//! reopen in the same boot. With 20 or more seeds every fault class must
//! occur.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 50), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`), all off by
//! default, honoured by the seeded harness:
//!
//! - `tears` (slice 030): zero extension on power loss, partial process
//!   writes and counted `create_dir_all` (G5, G6, G9);
//! - `open-cut` (slice 031): a reopen may be cut anywhere in the open,
//!   crashed and retried (`audit_util::cut_opens`);
//! - `reorder`, `stale`, `torn-sector` (slice 031): device models on every
//!   `SimFs` of the run (G3, G4, G14);
//! - `evict` (slice 031): process images, and the same-boot reopen after a
//!   sync failure, may evict what the failed sync lost (G7). The model owes
//!   only sync-acknowledged writes here already, so it is unchanged.
//!
//! Slice 033 (WAL v2): the slice 031 tolerance of WAL v1 tail refusals
//! (ruling 1) is gone. Every reopen is paranoid, as the store's default,
//! and a refusal of a torn or stale unsynced WAL tail fails the seed: the
//! v2 synced-length watermark tells such a tail from damage by proof.
//!
//! Not honoured: `faults`, `rot`, `full`. This suite injects its faults at
//! precise background steps through hooks, and its oracle models only a
//! sync failure (every sync fails from a point on); a one-off fault of any
//! op kind, a flipped bit, or a full disk needs the oracles `crash.rs` and
//! `table_cache_crash.rs` carry, which run the same engine paths.

mod audit_util;
mod bg_util;
mod codec_knob;
mod rdel_e2e_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bg_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Error, Options, Snapshot, WriteBatch};

const CRASHES_PER_SEED: u32 = 4;
const MAX_CYCLES: u32 = 10;
const MAX_OPS_PER_CYCLE: u64 = 120;
const MAX_LIVE_SNAPSHOTS: usize = 4;
const SEEDS_FOR_COUNTERS: usize = 20;
/// Writes run background steps first while this many memtables are
/// sealed, or L0 holds `RELIEVE_L0` tables, so that no write in `Manual`
/// mode reaches a stall (`max_imms` 8, `l0_stop_trigger` 64).
const RELIEVE_IMMS: usize = 3;
const RELIEVE_L0: usize = 24;

fn for_each_seed<T>(test: &str, f: impl Fn(u64) -> T) -> Vec<T> {
    let mut out = Vec::new();
    codec_knob::begin();
    for seed in seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 50) {
        match catch_unwind(AssertUnwindSafe(|| f(seed))) {
            Ok(t) => out.push(t),
            Err(p) => panic!(
                "{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    codec_knob::end(test);
    out
}

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"a\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..41 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    // Slice CE: `GLUON_CRASH_CODEC` adds compressible candidates.
    codec_knob::value(rng, |rng| {
        let n = match rng.below(16) {
            0 => 0,
            1 => 300 + rng.below(700),
            _ => 1 + rng.below(60),
        };
        rand_bytes(rng, n)
    })
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(1, 2) { 10 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

fn rand_bound(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let mut k = rand_key(rng, u);
    if rng.chance(1, 3) {
        k.push(0);
    }
    k
}

fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> (WriteBatch, Model) {
    let mut b = WriteBatch::new();
    let mut after = m.clone();
    for _ in 0..1 + rng.below(6) {
        let k = rand_key(rng, u);
        if rng.chance(7, 10) {
            let v = rand_value(rng);
            b.put(&k, &v);
            after.insert(k, v);
        } else {
            b.delete(&k);
            after.remove(&k);
        }
    }
    (b, after)
}

/// Small sizes, varied per seed, so that memtables seal, WAL segments roll
/// and compactions trigger often. `Manual` mode throughout.
/// Slice CC (IL9+IL10 minor 7): `cycle` picks the layout under
/// `GLUON_CRASH_ILV=switch` ([`ilv_layout`]).
fn options(seed: u64, cycle: u32) -> Options {
    let mut r = SimRng::new(seed ^ 0x0180_0180);
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1024 + r.below(3072) as usize;
        o.wal_segment_bytes = if r.chance(1, 2) {
            1024 + r.below(4096)
        } else {
            64 << 20
        };
        o.block_bytes = 128 + r.below(512) as usize;
        o.table_bytes = 1024 + r.below(3072);
        o.l0_compaction_trigger = 2 + r.below(3) as usize;
        o.level_base_bytes = 4096 + r.below(8192);
        o.level_multiplier = 2 + r.below(3);
        o.sync_writes = false;
        o.block_cache_bytes = if r.chance(1, 2) { 0 } else { 64 << 10 };
        o.background = Background::Manual;
        o.max_imms = 8;
        o.l0_stop_trigger = 64;
        o.value_layout = ilv_layout(seed, cycle);
        codec_knob::apply(&mut o, cycle);
        o
    }
}

/// IL9+IL10 (design 06 §I.4.5, §I.8 IL10): `GLUON_CRASH_ILV=<max_back>`
/// runs the harness with `value_layout: Interleaved { max_back }`, and
/// every recovered store must then also verify clean (`Db::verify`);
/// unset, `Runs` and no verify, as before.
///
/// Slice CC (IL9+IL10 minor 7): `GLUON_CRASH_ILV=switch`, as in
/// `crash.rs`: every open of cycle `c` uses `Runs` when `c` is even and
/// `Interleaved { max_back }` when it is odd, `max_back` = 1 + seed mod
/// 16, so a store holds both kinds of table and compactions convert them;
/// every recovered store verifies clean.
fn ilv_layout(seed: u64, cycle: u32) -> gluon_storage::db::ValueLayout {
    match std::env::var("GLUON_CRASH_ILV") {
        Ok(s) if s.trim() == "switch" => {
            if cycle.is_multiple_of(2) {
                gluon_storage::db::ValueLayout::Runs
            } else {
                gluon_storage::db::ValueLayout::Interleaved {
                    max_back: 1 + (seed % 16) as u8,
                }
            }
        }
        Ok(s) => gluon_storage::db::ValueLayout::Interleaved {
            max_back: s
                .trim()
                .parse()
                .expect("GLUON_CRASH_ILV must be a max_back (1..=16) or `switch`"),
        },
        Err(_) => gluon_storage::db::ValueLayout::Runs,
    }
}

/// IL9+IL10: with `GLUON_CRASH_ILV` set, `db` must verify clean.
/// Slice CE: and with `GLUON_CRASH_CODEC` set (every packed value
/// decodes).
fn verify_if_ilv(db: &Db, ctx: &str) {
    if std::env::var_os("GLUON_CRASH_ILV").is_none() && !codec_knob::on() {
        return;
    }
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{ctx}: verify after reopen: {e}"));
    assert!(
        r.is_clean(),
        "{ctx}: the recovered store does not verify clean: {:?}",
        r.problems.iter().take(8).collect::<Vec<_>>()
    );
    codec_knob::note(&r);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    PowerLoss,
    Process,
    ProcessThenPowerLoss,
}

fn crash_image(fs: &SimFs, end: End, rng: &mut SimRng) -> SimFs {
    match end {
        End::PowerLoss => fs.crash(CrashKind::PowerLoss, rng),
        End::Process => fs.crash(CrashKind::Process, rng),
        End::ProcessThenPowerLoss => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    flush_before_edit: u64,
    flush_random: u64,
    compact_before_edit: u64,
    compact_mid_merge: u64,
    compact_deleting_inputs: u64,
    compact_random: u64,
    write_with_sealed_memtables: u64,
    /// A random cut that landed in a background step.
    random_cut_in_step: u64,
    /// A random cut that landed elsewhere.
    random_cut_elsewhere: u64,
    background_sync_failure: u64,
    same_boot_reopen: u64,
    end_power_loss: u64,
    end_process: u64,
    end_process_then_power_loss: u64,
}

impl Counters {
    fn add(&mut self, o: &Counters) {
        self.flush_before_edit += o.flush_before_edit;
        self.flush_random += o.flush_random;
        self.compact_before_edit += o.compact_before_edit;
        self.compact_mid_merge += o.compact_mid_merge;
        self.compact_deleting_inputs += o.compact_deleting_inputs;
        self.compact_random += o.compact_random;
        self.write_with_sealed_memtables += o.write_with_sealed_memtables;
        self.random_cut_in_step += o.random_cut_in_step;
        self.random_cut_elsewhere += o.random_cut_elsewhere;
        self.background_sync_failure += o.background_sync_failure;
        self.same_boot_reopen += o.same_boot_reopen;
        self.end_power_loss += o.end_power_loss;
        self.end_process += o.end_process;
        self.end_process_then_power_loss += o.end_process_then_power_loss;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Write,
    Step,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Go,
    Crashed,
    SyncFailed { write: bool },
}

#[derive(Debug, Clone, Copy)]
enum Plan {
    None,
    Cut { at: u64, n: u64 },
    FlushBeforeEdit { at: u64 },
    FlushRandom { at: u64 },
    CompactBeforeEdit { at: u64 },
    CompactMidMerge { at: u64 },
    CompactDeletingInputs { at: u64 },
    CompactRandom { at: u64 },
    WriteWithSealed { at: u64 },
    SyncFail { at: u64 },
}

impl Plan {
    fn at(self) -> Option<u64> {
        match self {
            Plan::None => None,
            Plan::Cut { at, .. }
            | Plan::FlushBeforeEdit { at }
            | Plan::FlushRandom { at }
            | Plan::CompactBeforeEdit { at }
            | Plan::CompactMidMerge { at }
            | Plan::CompactDeletingInputs { at }
            | Plan::CompactRandom { at }
            | Plan::WriteWithSealed { at }
            | Plan::SyncFail { at } => Some(at),
        }
    }
}

/// What the hook recorded during an aimed step: (operation, path).
type Log = Arc<Mutex<Vec<(&'static str, PathBuf)>>>;

fn log_ev(log: &Log, ev: &Ev<'_>) {
    let kind = match ev {
        Ev::Create(_) => "create",
        Ev::Append { .. } => "append",
        Ev::Sync(_) => "sync",
        Ev::Open(_) => "open",
        Ev::Read { .. } => "read",
        Ev::Rename(..) => "rename",
        Ev::Remove(_) => "remove",
        Ev::SyncDir(_) => "sync_dir",
        Ev::SyncFile(_) => "sync_file",
    };
    log.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((kind, ev.path().to_path_buf()));
}

struct Run {
    /// Slice 030/031: the opt-in knobs.
    knobs: audit_util::Knobs,
    rng: SimRng,
    seed: u64,
    u: Vec<Vec<u8>>,
    sim: SimFs,
    fs: Arc<HookFs>,
    db: Option<Db>,
    states: Vec<Model>,
    /// `seqs[i]`: the largest seq returned by a write up to `states[i]`.
    seqs: Vec<Seq>,
    lo: usize,
    session_seq: Option<Seq>,
    floor: Seq,
    snaps: Vec<(Snapshot, usize)>,
    sync_failing: bool,
    cycle: u32,
    op: u64,
    trail: Vec<String>,
    c: Counters,
}

impl Run {
    fn new(seed: u64) -> Run {
        let knobs = audit_util::Knobs::from_env();
        let sim = knobs.sim();
        let fs = HookFs::over(&sim);
        Run {
            knobs,
            rng: SimRng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x0180),
            seed,
            u: universe(),
            sim,
            fs,
            db: None,
            states: vec![Model::new()],
            seqs: vec![0],
            lo: 0,
            session_seq: None,
            floor: 0,
            snaps: Vec::new(),
            sync_failing: false,
            cycle: 0,
            op: 0,
            trail: Vec::new(),
            c: Counters::default(),
        }
    }

    fn opts(&self) -> Options {
        options(self.seed, self.cycle)
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("store is open")
    }

    fn ctx(&self) -> String {
        let n = self.trail.len();
        let recent = self.trail[n.saturating_sub(10)..].join(", ");
        format!(
            "cycle {} op {} (lo {}, hi {}; recent: {recent})",
            self.cycle,
            self.op,
            self.lo,
            self.states.len() - 1
        )
    }

    fn note(&mut self, s: impl Into<String>) {
        self.trail.push(s.into());
    }

    fn current(&self) -> &Model {
        self.states.last().unwrap()
    }

    fn drop_db(&mut self) {
        self.snaps.clear();
        self.db = None;
    }

    // -- failures -----------------------------------------------------------

    fn failed(&mut self, class: Class, e: &Error) -> Flow {
        if self.sim.is_powered_off() {
            return Flow::Crashed;
        }
        if self.sync_failing && class != Class::Other {
            return Flow::SyncFailed {
                write: class == Class::Write,
            };
        }
        panic!(
            "{}: {class:?} failed with no fault injected: {e}",
            self.ctx()
        );
    }

    fn read_failed(&mut self, what: &str, e: &Error) -> Flow {
        if self.sim.is_powered_off() {
            return Flow::Crashed;
        }
        panic!("{}: {what} failed with power on: {e}", self.ctx());
    }

    // -- ops ----------------------------------------------------------------

    /// Runs background steps until no write can stall.
    fn relieve(&mut self) -> Flow {
        for _ in 0..1000 {
            let s = self.db().shape();
            if s.imms < RELIEVE_IMMS && l0(&s) < RELIEVE_L0 {
                return Flow::Go;
            }
            match self.step() {
                (Flow::Go, false) => {
                    panic!("{}: no background work ran with {s:?} pending", self.ctx())
                }
                (Flow::Go, true) => {}
                (f, _) => return f,
            }
        }
        panic!("{}: background work never caught up", self.ctx());
    }

    fn write(&mut self, sync: bool) -> Flow {
        let f = self.relieve();
        if f != Flow::Go {
            return f;
        }
        let (batch, after) = rand_batch(&mut self.rng, &self.u, self.states.last().unwrap());
        self.note(format!("write {} sync={sync}", batch.len()));
        let r = self.db().write(&batch, sync);
        match r {
            Ok(seq) => {
                assert!(
                    !(sync && self.sync_failing),
                    "{}: a sync write was acknowledged while every sync fails",
                    self.ctx()
                );
                let first = seq.saturating_sub(u64::from(batch.len()) - 1);
                match self.session_seq {
                    Some(prev) => assert_eq!(
                        first,
                        prev + 1,
                        "{}: seqs within one session are contiguous",
                        self.ctx()
                    ),
                    None => assert!(
                        first > self.floor,
                        "{}: first seq {first} after reopen is not above {}",
                        self.ctx(),
                        self.floor
                    ),
                }
                self.session_seq = Some(seq);
                self.states.push(after);
                let top = *self.seqs.last().unwrap();
                self.seqs.push(top.max(seq));
                if sync {
                    self.lo = self.states.len() - 1;
                }
                Flow::Go
            }
            Err(Error::Poisoned) => {
                if self.sim.is_powered_off() {
                    return Flow::Crashed;
                }
                if self.sync_failing {
                    return Flow::SyncFailed { write: false };
                }
                panic!("{}: write returned Poisoned with no fault", self.ctx());
            }
            Err(e) => {
                self.states.push(after);
                let top = *self.seqs.last().unwrap();
                self.seqs.push(top);
                self.failed(Class::Write, &e)
            }
        }
    }

    /// One `run_background_once`; on `Ok` the data must be unchanged.
    /// Returns the flow and whether there was work.
    fn step(&mut self) -> (Flow, bool) {
        self.note("step");
        match self.db().run_background_once() {
            Ok(work) => {
                let want = pairs(self.current());
                match self.db().scan(b"", None, usize::MAX) {
                    Ok(got) => {
                        if got != want {
                            panic!(
                                "{}: a background step changed the data: {}",
                                self.ctx(),
                                diff(&got, &want)
                            );
                        }
                        (Flow::Go, work)
                    }
                    Err(e) => (self.read_failed("scan after a step", &e), work),
                }
            }
            Err(e) => (self.failed(Class::Step, &e), false),
        }
    }

    fn drain(&mut self) -> Flow {
        self.note("drain");
        for _ in 0..2000 {
            match self.step() {
                (Flow::Go, true) => {}
                (Flow::Go, false) => return Flow::Go,
                (f, _) => return f,
            }
        }
        panic!("{}: background work never ran out", self.ctx());
    }

    fn random_op(&mut self) -> Flow {
        match self.rng.below(100) {
            0..=44 => {
                let sync = self.rng.chance(1, 4);
                self.write(sync)
            }
            45..=56 => self.step().0,
            57..=60 => self.drain(),
            61..=64 => {
                self.note("sync_wal");
                match self.db().sync_wal() {
                    Ok(()) => {
                        assert!(
                            !self.sync_failing,
                            "{}: sync_wal succeeded while every sync fails",
                            self.ctx()
                        );
                        self.lo = self.states.len() - 1;
                        Flow::Go
                    }
                    Err(e) => self.failed(Class::Other, &e),
                }
            }
            65..=74 => self.check(),
            75..=82 => self.scan(),
            83..=88 => {
                if self.snaps.len() < MAX_LIVE_SNAPSHOTS {
                    self.note("snapshot");
                    let s = self.db().snapshot();
                    self.snaps.push((s, self.states.len() - 1));
                }
                Flow::Go
            }
            89..=95 => self.snap_read(),
            _ => {
                if !self.snaps.is_empty() {
                    self.note("drop snapshot");
                    let i = self.rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.remove(i);
                }
                Flow::Go
            }
        }
    }

    fn check(&mut self) -> Flow {
        self.note("check");
        let want = pairs(self.current());
        match self.db().scan(b"", None, usize::MAX) {
            Ok(got) => {
                if got != want {
                    panic!("{}: full scan: {}", self.ctx(), diff(&got, &want));
                }
            }
            Err(e) => return self.read_failed("scan", &e),
        }
        let keys: Vec<Vec<u8>> = (0..1 + self.rng.below(6))
            .map(|_| rand_key(&mut self.rng, &self.u))
            .collect();
        for k in &keys {
            match self.db().get(k) {
                Ok(v) => assert_eq!(
                    v.as_ref(),
                    self.current().get(k),
                    "{}: get {}",
                    self.ctx(),
                    show(k)
                ),
                Err(e) => return self.read_failed("get", &e),
            }
        }
        Flow::Go
    }

    fn scan(&mut self) -> Flow {
        let a = rand_bound(&mut self.rng, &self.u);
        let b = rand_bound(&mut self.rng, &self.u);
        let end = self.rng.chance(1, 2).then_some(b.as_slice());
        let limit = 1 + self.rng.below(20) as usize;
        self.note("scan");
        match self.db().scan(&a, end, limit) {
            Ok(got) => {
                let want = model_scan(self.current(), &a, end, limit);
                if got != want {
                    panic!("{}: scan: {}", self.ctx(), diff(&got, &want));
                }
                Flow::Go
            }
            Err(e) => self.read_failed("scan", &e),
        }
    }

    fn snap_read(&mut self) -> Flow {
        if self.snaps.is_empty() {
            return Flow::Go;
        }
        self.note("snapshot read");
        let i = self.rng.below(self.snaps.len() as u64) as usize;
        let k = rand_key(&mut self.rng, &self.u);
        let a = rand_bound(&mut self.rng, &self.u);
        let limit = 1 + self.rng.below(20) as usize;
        let (snap, idx) = &self.snaps[i];
        let m = &self.states[*idx];
        let db = self.db.as_ref().unwrap();
        let got = match db.get_at(snap, &k) {
            Ok(v) => v,
            Err(e) => return self.read_failed("get_at", &e),
        };
        assert_eq!(
            got.as_ref(),
            m.get(&k),
            "{}: get_at {}",
            self.ctx(),
            show(&k)
        );
        let got = match db.scan_at(snap, &a, None, limit) {
            Ok(v) => v,
            Err(e) => return self.read_failed("scan_at", &e),
        };
        let want = model_scan(m, &a, None, limit);
        if got != want {
            panic!("{}: scan_at: {}", self.ctx(), diff(&got, &want));
        }
        Flow::Go
    }

    // -- set-ups for aimed faults ---------------------------------------------

    /// Writes until a memtable seals (no background step in between).
    fn seal_one(&mut self) -> Flow {
        let start = self.db().shape().imms;
        for _ in 0..3000 {
            if self.db().shape().imms > start {
                return Flow::Go;
            }
            let sync = self.rng.chance(1, 4);
            let f = self.write(sync);
            if f != Flow::Go {
                return f;
            }
        }
        panic!("{}: no memtable sealed after 3000 writes", self.ctx());
    }

    /// Exactly one flush pending, nothing else.
    fn only_a_flush_pending(&mut self) -> Flow {
        for f in [self.drain(), self.seal_one()] {
            if f != Flow::Go {
                return f;
            }
        }
        let s = self.db().shape();
        assert_eq!(s.imms, 1, "{}: {s:?}", self.ctx());
        Flow::Go
    }

    /// Exactly one compaction pending (L0 at its trigger), nothing else.
    fn only_a_compaction_pending(&mut self) -> Flow {
        let f = self.drain();
        if f != Flow::Go {
            return f;
        }
        let trigger = self.opts().l0_compaction_trigger;
        for _ in 0..trigger + 1 {
            if l0(&self.db().shape()) >= trigger {
                break;
            }
            let f = self.seal_one();
            if f != Flow::Go {
                return f;
            }
            match self.step() {
                (Flow::Go, true) => {}
                (Flow::Go, false) => panic!("{}: a sealed memtable was not flushed", self.ctx()),
                (f, _) => return f,
            }
        }
        let s = self.db().shape();
        assert!(
            s.imms == 0 && l0(&s) >= trigger,
            "{}: wanted L0 at the trigger {trigger} and nothing sealed: {s:?}",
            self.ctx()
        );
        Flow::Go
    }

    /// Runs one background step with the hook cutting power at the first
    /// event `cut_at` accepts, and returns the events the step issued up to
    /// the cut. The step must reach the cut and fail.
    fn aimed_step(
        &mut self,
        what: &str,
        cut_at: impl Fn(&Ev<'_>) -> bool + Send + Sync + 'static,
    ) -> Vec<(&'static str, PathBuf)> {
        self.note(format!("aimed step: {what}"));
        let fired = Arc::new(AtomicBool::new(false));
        let log: Log = Arc::default();
        {
            let (fired, log, sim) = (Arc::clone(&fired), Arc::clone(&log), self.sim.clone());
            self.fs.set_hook(move |ev| {
                if fired.load(Ordering::SeqCst) {
                    return Ok(());
                }
                log_ev(&log, ev);
                if cut_at(ev) {
                    fired.store(true, Ordering::SeqCst);
                    sim.cut_power();
                }
                Ok(())
            });
        }
        let r = self.db().run_background_once();
        self.fs.clear_hook();
        assert!(
            fired.load(Ordering::SeqCst),
            "{}: the {what} step never reached its cut point; it returned {r:?}",
            self.ctx()
        );
        assert!(
            r.is_err() && self.sim.is_powered_off(),
            "{}: the {what} step went on after the power cut: {r:?}",
            self.ctx()
        );
        log.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Rule 3 before a manifest edit: every table the step created was
    /// synced, and the store directory was synced after the last of them.
    fn assert_synced_before_edit(&self, what: &str, log: &[(&'static str, PathBuf)]) {
        let dir = Path::new(DIR);
        let created: Vec<&PathBuf> = log
            .iter()
            .filter(|(k, p)| *k == "create" && is_table(p))
            .map(|(_, p)| p)
            .collect();
        assert!(
            !created.is_empty() || what.starts_with("compaction"),
            "{}: the {what} step created no table: {log:?}",
            self.ctx()
        );
        let mut last_sync = 0;
        for t in &created {
            let i = log
                .iter()
                .rposition(|(k, p)| *k == "sync" && p == *t)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: {what}: table {} not synced before the manifest edit: {log:?}",
                        self.ctx(),
                        t.display()
                    )
                });
            last_sync = last_sync.max(i);
        }
        if !created.is_empty() {
            assert!(
                log[last_sync..]
                    .iter()
                    .any(|(k, p)| *k == "sync_dir" && p == dir),
                "{}: {what}: the directory was not synced after the new tables and before \
                 the manifest edit: {log:?}",
                self.ctx()
            );
        }
    }

    fn inject(&mut self, plan: Plan) -> Flow {
        match plan {
            Plan::None => Flow::Go,
            Plan::Cut { n, .. } => {
                self.note(format!("cut after {n}"));
                self.sim.cut_power_after(n);
                Flow::Go
            }
            Plan::FlushBeforeEdit { .. } => {
                let f = self.only_a_flush_pending();
                if f != Flow::Go {
                    return f;
                }
                let log = self.aimed_step(
                    "flush",
                    |ev| matches!(ev, Ev::Append { path, .. } if is_manifest(path)),
                );
                self.assert_synced_before_edit("flush", &log);
                self.c.flush_before_edit += 1;
                Flow::Crashed
            }
            Plan::CompactBeforeEdit { .. } => {
                let f = self.only_a_compaction_pending();
                if f != Flow::Go {
                    return f;
                }
                let log = self.aimed_step(
                    "compaction (edit)",
                    |ev| matches!(ev, Ev::Append { path, .. } if is_manifest(path)),
                );
                self.assert_synced_before_edit("compaction", &log);
                self.c.compact_before_edit += 1;
                Flow::Crashed
            }
            Plan::CompactMidMerge { .. } => {
                let f = self.only_a_compaction_pending();
                if f != Flow::Go {
                    return f;
                }
                let k = 1 + self.rng.below(4);
                let seen = AtomicU64::new(0);
                self.aimed_step("compaction (merge)", move |ev| match ev {
                    Ev::Append { path, .. } if is_table(path) => {
                        seen.fetch_add(1, Ordering::SeqCst) + 1 >= k
                    }
                    // Every output was dropped, or fewer than k appends:
                    // cut at the edit instead.
                    Ev::Append { path, .. } => is_manifest(path),
                    _ => false,
                });
                self.c.compact_mid_merge += 1;
                Flow::Crashed
            }
            Plan::CompactDeletingInputs { .. } => {
                let f = self.only_a_compaction_pending();
                if f != Flow::Go {
                    return f;
                }
                let log = self.aimed_step(
                    "compaction (delete)",
                    |ev| matches!(ev, Ev::Remove(p) if is_table(p)),
                );
                // Rule 3: an input goes only after the edit dropping it is
                // synced.
                let edit = log
                    .iter()
                    .rposition(|(k, p)| *k == "append" && is_manifest(p))
                    .unwrap_or_else(|| {
                        panic!(
                            "{}: input removed with no manifest edit: {log:?}",
                            self.ctx()
                        )
                    });
                assert!(
                    log[edit..]
                        .iter()
                        .any(|(k, p)| *k == "sync" && is_manifest(p)),
                    "{}: input removed before the edit was synced: {log:?}",
                    self.ctx()
                );
                self.c.compact_deleting_inputs += 1;
                Flow::Crashed
            }
            Plan::FlushRandom { .. } | Plan::CompactRandom { .. } => {
                let flush = matches!(plan, Plan::FlushRandom { .. });
                let f = if flush {
                    self.only_a_flush_pending()
                } else {
                    self.only_a_compaction_pending()
                };
                if f != Flow::Go {
                    return f;
                }
                let n = self.rng.below(if flush { 16 } else { 40 });
                self.note(format!("cut after {n}, then a step"));
                self.sim.cut_power_after(n);
                let (f, _) = self.step();
                if f == Flow::Crashed {
                    if flush {
                        self.c.flush_random += 1;
                    } else {
                        self.c.compact_random += 1;
                    }
                }
                f
            }
            Plan::WriteWithSealed { .. } => {
                if self.db().shape().imms == 0 {
                    let f = self.seal_one();
                    if f != Flow::Go {
                        return f;
                    }
                }
                let n = self.rng.below(3);
                self.note(format!("cut after {n}, then a write"));
                self.sim.cut_power_after(n);
                let sync = self.rng.chance(1, 2);
                let f = self.write(sync);
                if f == Flow::Crashed {
                    self.c.write_with_sealed_memtables += 1;
                }
                f
            }
            Plan::SyncFail { .. } => {
                let f = self.only_a_flush_pending();
                if f != Flow::Go {
                    return f;
                }
                self.note("syncs fail from here");
                self.sim.set_fail_syncs(true);
                self.sync_failing = true;
                let (f, _) = self.step();
                assert!(
                    matches!(f, Flow::SyncFailed { .. }),
                    "{}: a flush step succeeded while every sync fails",
                    self.ctx()
                );
                self.c.background_sync_failure += 1;
                f
            }
        }
    }

    fn pick_plan(&mut self, n_ops: u64) -> Plan {
        if n_ops == 0 {
            return Plan::None;
        }
        let at = self.rng.below(n_ops);
        match self.rng.below(10) {
            0 => Plan::None,
            // `n` is drawn by `scale_cut`, once the dry run has counted
            // what the cycle does from `at` on.
            1 => Plan::Cut { at, n: 0 },
            2 => Plan::FlushBeforeEdit { at },
            3 => Plan::FlushRandom { at },
            4 => Plan::CompactBeforeEdit { at },
            5 => Plan::CompactMidMerge { at },
            6 => Plan::CompactDeletingInputs { at },
            7 => Plan::CompactRandom { at },
            8 => Plan::WriteWithSealed { at },
            _ => Plan::SyncFail { at },
        }
    }

    /// Slice 040 review (L1): a random cut lands on one of the mutating
    /// operations the cycle makes from op `at` on, counted on a dry run
    /// ([`Run::rehearse`]), not after a fixed `below(300)`: a table v2
    /// step makes far fewer operations than a v1 one (whole 4 KiB pages,
    /// one append each), so a fixed range mostly ran past the cycle's end
    /// and no cut ever landed inside a step. The offset is drawn from its
    /// own generator, so the cycle's ops draw what the dry run drew.
    fn scale_cut(&mut self, n_ops: u64, plan: Plan) -> Plan {
        let Plan::Cut { at, .. } = plan else {
            return plan;
        };
        let mut pick = SimRng::new(self.rng.next_u64());
        let ops = self.rehearse(n_ops, at);
        self.note(format!("dry run: {ops} mutating ops from op {at}"));
        Plan::Cut {
            at,
            n: if ops == 0 { 0 } else { pick.below(ops) },
        }
    }

    /// The mutating operations (`SimFs::mutating_ops`) that ops `at..n_ops`
    /// of this cycle make, on a dry run: a copy of the file system as it
    /// is now ([`SimFs::fork`]), a store opened on it, and a copy of the
    /// run's generator and model, running the cycle's ops with no fault.
    /// Called at the start of a cycle, right after an open (and maybe a
    /// drain), when no snapshot is live and nothing is only in the
    /// process, so the copy holds the same data and draws the same ops;
    /// its file numbers and WAL segments may differ, so the count is an
    /// estimate of the real cycle's, which is all the cut needs.
    fn rehearse(&self, n_ops: u64, at: u64) -> u64 {
        assert!(
            self.snaps.is_empty() && self.states.len() == 1,
            "{}: a dry run starts a cycle",
            self.ctx()
        );
        let sim = self.sim.fork();
        let fs = HookFs::over(&sim);
        let db = open(fs.clone(), audit_util::paranoid(self.opts(), true))
            .unwrap_or_else(|e| panic!("{}: dry run: open: {e}", self.ctx()));
        let mut dry = Run {
            knobs: self.knobs,
            rng: self.rng.clone(),
            seed: self.seed,
            u: self.u.clone(),
            sim: sim.clone(),
            fs,
            db: Some(db),
            states: self.states.clone(),
            seqs: self.seqs.clone(),
            lo: self.lo,
            session_seq: None,
            floor: self.floor,
            snaps: Vec::new(),
            sync_failing: false,
            cycle: self.cycle,
            op: 0,
            trail: vec![format!("dry run of cycle {}", self.cycle)],
            c: Counters::default(),
        };
        let f = dry.run_ops(at, Plan::None);
        assert_eq!(f, Flow::Go, "{}: dry run", dry.ctx());
        let from = sim.mutating_ops();
        let f = dry.run_ops(n_ops - at, Plan::None);
        assert_eq!(f, Flow::Go, "{}: dry run", dry.ctx());
        let ops = sim.mutating_ops() - from;
        dry.drop_db();
        ops
    }

    fn run_ops(&mut self, n_ops: u64, plan: Plan) -> Flow {
        let random_cut = matches!(plan, Plan::Cut { .. });
        for i in 0..n_ops {
            self.op = i;
            if plan.at() == Some(i) {
                let f = self.inject(plan);
                if f != Flow::Go {
                    return f;
                }
            }
            let in_step = self.trail.len();
            let f = self.random_op();
            if f != Flow::Go {
                if random_cut && f == Flow::Crashed {
                    if self.trail[in_step..].iter().any(|s| s == "step") {
                        self.c.random_cut_in_step += 1;
                    } else {
                        self.c.random_cut_elsewhere += 1;
                    }
                }
                return f;
            }
        }
        Flow::Go
    }

    /// Requirement 7 in `Manual` mode: after a background sync failure,
    /// writes are `Poisoned`, steps fail, and reads and snapshots still see
    /// every write that was published.
    fn after_sync_failure(&mut self, failed_write: bool) {
        let ctx = self.ctx();
        let db = self.db();
        let mut b = WriteBatch::new();
        b.put(b"after poisoning", b"x");
        for sync in [false, true] {
            let r = db.write(&b, sync);
            assert!(
                matches!(r, Err(Error::Poisoned)),
                "{ctx}: write (sync={sync}) after a failed sync: {r:?}"
            );
        }
        assert!(
            db.run_background_once().is_err(),
            "{ctx}: a background step on a poisoned store"
        );
        let got = db
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: reads must keep working: {e}"));
        let hi = self.states.len() - 1;
        let candidates: Vec<usize> = if failed_write {
            vec![hi - 1, hi]
        } else {
            vec![hi]
        };
        assert!(
            candidates.iter().any(|&i| pairs(&self.states[i]) == got),
            "{ctx}: after poisoning, reads show none of states {candidates:?}: {}",
            diff(&got, &pairs(&self.states[hi]))
        );
        for (snap, idx) in &self.snaps {
            let got = db
                .scan_at(snap, b"", None, usize::MAX)
                .unwrap_or_else(|e| panic!("{ctx}: scan_at after poisoning: {e}"));
            let want = pairs(&self.states[*idx]);
            assert!(
                got == want,
                "{ctx}: snapshot after poisoning: {}",
                diff(&got, &want)
            );
        }
    }

    // -- reopen ---------------------------------------------------------------

    fn reopen(&mut self, mut img: SimFs) {
        // Slice 031 (`open-cut`): the open may be cut anywhere, crashed and
        // retried.
        let o = self.opts();
        let cuts = audit_util::cut_opens(&self.knobs, &mut img, &mut self.rng, |f| {
            open(Arc::new(f.clone()), o.clone())
        });
        if cuts > 0 {
            self.note(format!("{cuts} cut opens"));
        }
        self.sim = img;
        self.fs = HookFs::over(&self.sim);
        // Slice 033: paranoid, with no WAL v1 tail tolerance.
        let db = open(self.fs.clone(), audit_util::paranoid(self.opts(), true))
            .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx()));
        self.db = Some(db);
        self.sync_failing = false;
        let k = self.verify_recovered();
        // Tables a crashed step left behind are gone; every table file is
        // in the version.
        let s = self.db().shape();
        let files = table_files(&*self.fs);
        assert_eq!(
            files.len(),
            s.tables.iter().sum::<usize>(),
            "{}: table files {files:?} against the version {s:?}",
            self.ctx()
        );
        let base = self.states[k].clone();
        self.floor = self.seqs[k];
        self.states = vec![base];
        self.seqs = vec![self.floor];
        self.lo = 0;
        self.session_seq = None;
    }

    fn verify_recovered(&self) -> usize {
        let ctx = self.ctx();
        let db = self.db();
        let got = db
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: scan after reopen: {e}"));
        let hi = self.states.len() - 1;
        let Some(k) = (self.lo..=hi).find(|&k| pairs(&self.states[k]) == got) else {
            panic!(
                "{ctx}: recovered state is not the model after any prefix k in [{}, {hi}]; \
                 against k = {}: {}; against k = {hi}: {}",
                self.lo,
                self.lo,
                diff(&got, &pairs(&self.states[self.lo])),
                diff(&got, &pairs(&self.states[hi]))
            );
        };
        let m = &self.states[k];
        for key in &self.u {
            let g = db
                .get(key)
                .unwrap_or_else(|e| panic!("{ctx}: get after reopen: {e}"));
            assert_eq!(
                g.as_ref(),
                m.get(key),
                "{ctx}: get {} after reopen (k = {k})",
                show(key)
            );
        }
        verify_if_ilv(db, &ctx);
        k
    }
}

fn crash_cycles(seed: u64) -> Counters {
    let mut r = Run::new(seed);
    let db = open(r.fs.clone(), r.opts()).unwrap_or_else(|e| panic!("first open: {e}"));
    r.db = Some(db);
    let mut crashes = 0;
    while crashes < CRASHES_PER_SEED && r.cycle < MAX_CYCLES {
        r.cycle += 1;
        r.trail.clear();
        let n_ops = 1 + r.rng.below(MAX_OPS_PER_CYCLE);
        let plan = r.pick_plan(n_ops);
        let plan = r.scale_cut(n_ops, plan);
        r.note(format!("{n_ops} ops, {plan:?}"));
        let flow = r.run_ops(n_ops, plan);
        if let Flow::SyncFailed { write } = flow {
            r.after_sync_failure(write);
            if r.rng.chance(1, 2) {
                r.note("same-boot reopen");
                r.drop_db();
                r.sim.set_fail_syncs(false);
                let sim = r.sim.clone();
                // Slice 031 (`evict`): what the failed sync lost may be
                // evicted before the reopen.
                audit_util::evict_same_boot(&r.knobs, &sim, &mut r.rng);
                r.reopen(sim);
                r.c.same_boot_reopen += 1;
                continue;
            }
        }
        let end = match r.rng.below(3) {
            0 => End::PowerLoss,
            1 => End::Process,
            _ => End::ProcessThenPowerLoss,
        };
        match end {
            End::PowerLoss => r.c.end_power_loss += 1,
            End::Process => r.c.end_process += 1,
            End::ProcessThenPowerLoss => r.c.end_process_then_power_loss += 1,
        }
        r.note(format!("{end:?}"));
        let img = crash_image(&r.sim, end, &mut r.rng);
        r.drop_db();
        crashes += 1;
        r.reopen(img);
        // Recovery, then background work on what it recovered.
        if r.rng.chance(1, 2) {
            let f = r.drain();
            assert_eq!(f, Flow::Go, "{}: drain after reopen", r.ctx());
        }
    }
    r.drop_db();
    r.c
}

/// Acceptance 4: crashes during background flushes and compactions, at
/// precise points and at random ones, recover a valid prefix holding every
/// acknowledged synced write, over several crash cycles per seed.
#[test]
fn background_crash_cycles_recover_a_valid_prefix() {
    let per_seed = for_each_seed(
        "background_crash_cycles_recover_a_valid_prefix",
        crash_cycles,
    );
    let mut c = Counters::default();
    for s in &per_seed {
        c.add(s);
    }
    eprintln!(
        "background_crash_cycles_recover_a_valid_prefix: {} seeds, {c:#?}",
        per_seed.len(),
    );
    // Slice 031 (review L5): what the new knobs changed.
    eprintln!("bg_crash: knob firings: {}", audit_util::knob_firings());
    if per_seed.len() < SEEDS_FOR_COUNTERS {
        return;
    }
    let classes = [
        ("flush cut at its manifest edit", c.flush_before_edit),
        ("flush cut at a random op", c.flush_random),
        ("compaction cut at its manifest edit", c.compact_before_edit),
        ("compaction cut mid-merge", c.compact_mid_merge),
        ("compaction cut deleting inputs", c.compact_deleting_inputs),
        ("compaction cut at a random op", c.compact_random),
        (
            "write cut with sealed memtables pending",
            c.write_with_sealed_memtables,
        ),
        ("random cut inside a step", c.random_cut_in_step),
        ("background sync failure", c.background_sync_failure),
        ("same-boot reopen", c.same_boot_reopen),
        ("power loss", c.end_power_loss),
        ("process crash", c.end_process),
        (
            "process crash then power loss",
            c.end_process_then_power_loss,
        ),
    ];
    for (name, n) in classes {
        assert!(
            n > 0,
            "fault class never occurred over {} seeds: {name}; {c:#?}",
            per_seed.len()
        );
    }
}

/// The flush of the oldest of two or more sealed memtables cut exactly between
/// its table sync and its manifest edit, after a synced write: the
/// recovered store holds every write (all were synced), and the orphan
/// table is deleted (checked by `reopen`).
#[test]
fn flush_cut_before_its_edit_with_a_newer_sealed_memtable_loses_nothing_synced() {
    for_each_seed(
        "flush_cut_before_its_edit_with_a_newer_sealed_memtable_loses_nothing_synced",
        |seed| {
            let mut r = Run::new(seed ^ 0xF1);
            r.db = Some(open(r.fs.clone(), r.opts()).unwrap());
            for _ in 0..2 {
                assert_eq!(r.seal_one(), Flow::Go, "{}", r.ctx());
            }
            assert_eq!(r.write(true), Flow::Go, "{}", r.ctx());
            // The synced write may have sealed a third.
            assert!(r.db().shape().imms >= 2, "{}", r.ctx());
            let want = r.current().clone();
            let log = r.aimed_step(
                "flush",
                |ev| matches!(ev, Ev::Append { path, .. } if is_manifest(path)),
            );
            r.assert_synced_before_edit("flush", &log);
            let end = if seed % 2 == 0 {
                End::PowerLoss
            } else {
                End::ProcessThenPowerLoss
            };
            let img = crash_image(&r.sim, end, &mut r.rng);
            r.drop_db();
            // Slice CE: the reopen starts cycle 1, so under
            // `GLUON_CRASH_CODEC=switch` it opens with compression on (the
            // first open, cycle 0, had it off); no effect without the knobs
            // but `GLUON_CRASH_ILV=switch`'s layout switch.
            r.cycle += 1;
            r.reopen(img);
            assert_db_eq(r.db(), &want, &r.u, "after the flush crash");
            let f = r.drain();
            assert_eq!(f, Flow::Go, "{}", r.ctx());
            assert_db_eq(r.db(), &want, &r.u, "after the flush crash, drained");
            // Slice CE: the only flush before the crash was cut before its
            // edit, so the recovery holds no table of it, and what it
            // recovered may still be all in memtables after the drain.
            // Under `GLUON_CRASH_CODEC` a flush of it then writes the
            // packed tables the knob asks for: verify (and count) them.
            if codec_knob::on() {
                r.db()
                    .flush()
                    .unwrap_or_else(|e| panic!("{}: flush after the drain: {e}", r.ctx()));
                assert_db_eq(r.db(), &want, &r.u, "after the flush crash, flushed");
                verify_if_ilv(r.db(), &format!("{}: flushed", r.ctx()));
            }
        },
    );
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `bg_crash`: cuts inside a flush with fragments and inside a compaction whose fragments span output cuts.
#[test]
fn range_deletes_cut_inside_flush_and_compaction() {
    rdel_e2e_util::crash_cases::cut_inside_flush_and_compaction();
}

// ---------------------------------------------------------------------------
// Slice 049e §5.7: compaction GC (new functions only; the cases live in
// `rdel_gc_util/crash_cases.rs`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

#[path = "rdel_gc_util/crash_cases.rs"]
mod rdel_gc_crash;

/// Slice 049e §5.7 `bg_crash`: cuts inside triggered compactions that drop versions and floors at a non-bottom level, with data beneath part of the range.
#[test]
fn range_deletes_gc_cut_inside_gc_compaction() {
    rdel_gc_crash::cut_inside_gc_compaction();
}
