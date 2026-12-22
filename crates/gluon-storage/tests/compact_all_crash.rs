//! Slice 023, acceptance 3: power loss at every point of a multi-step
//! `Db::compact_all`.
//!
//! # The model
//!
//! As in `crash.rs`: `states[0]` is the store when a cycle begins and
//! `states[i]` the state after the i-th attempted write. After a crash and
//! reopen the store must equal `states[k]` for some `lo <= k <= hi`: `lo`
//! is the last acknowledged durable point (a synced write, or a `flush()`
//! or `compact_all()` that returned `Ok`), `hi` the last attempted write.
//! When the cycle ends in a `Process` crash only, every acknowledged write
//! survives: `k >= acked`. A compaction step changes no logical state, so a
//! cut inside one may lose nothing and resurrect nothing.
//!
//! `compact_all` first flushes the memtable (requirement 1) with an
//! ordinary flush, whose edit is synced before any compaction step starts.
//! So once a cut lands in a step, every write before the call is durable:
//! the recovered store must be exactly the newest state.
//!
//! # A cycle
//!
//! 1. Random ops: writes over a small key universe (sync or not, edge keys
//!    among them, deletes), snapshots taken, read and released, `flush()`,
//!    `compact()`, and now and then a `compact_all()` that must complete.
//! 2. The fault. `compact()` settles the store; a few rounds of writes and
//!    `flush()` add L0 tables; more writes fill the memtable. D (the
//!    deepest non-empty level once the memtable is flushed) is computed
//!    from the shape, so the call runs D steps: phase 0 is its flush,
//!    phase s+1 the step L(s)→L(s+1). The plan is one of:
//!    - a power cut by the `HookFs` hook at a point of step s, for s in
//!      0..D: the k-th output append (mid-merge), the first output sync,
//!      the directory sync before the edit, the edit's append (before the
//!      edit), the edit's sync, the first input removal (after the edit),
//!      a later input removal, or a directory sync after a removal: the
//!      first, or the one after the last removal (while inputs are
//!      deleted);
//!    - a cut at a point of the flush phase;
//!    - a cut after a random number of mutating operations;
//!    - none: the call completes.
//! 3. A power loss, a process crash, or a process crash then a power loss
//!    of its image; the manifest of the image is checked against the
//!    point (before the edit: the step's inputs are all still listed and
//!    none of its outputs; after it: the outputs and none of the inputs);
//!    then reopen and check the data. Half the time a `compact_all` then
//!    runs on the recovered store, to completion.
//!
//! Aimed cuts also check durability rule 3 from the hook's log (outputs
//! synced, then the directory, before the edit; no input removed before
//! the edit is synced). A cut at a directory sync after a removal checks
//! which tables are gone (slice RPR-1): the inputs go oldest data first,
//! in groups with a directory sync after each ([`step_groups`]), so at the
//! first sync exactly the first group is gone, and at the last sync every
//! group, in order: exactly the step's inputs, every table of L and every
//! table of L+1.
//!
//! Modes rotate by seed: `Manual`, `Inline`, `Threads`. In `Threads` the
//! store is closed and reopened before the faulted call with level targets
//! no level reaches: the slot is claimed per step (requirement 3), so a
//! triggered background compaction may run between two steps, and its
//! edit would shift the phases the hook aims at. With 20 or more seeds,
//! every point class must have fired at step 0 and at step 1.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 100), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`), all off by
//! default, honoured by the seeded harness:
//!
//! - `tears` (slice 030): zero extension on power loss, partial process
//!   writes and counted `create_dir_all` (G5, G6, G9);
//! - `open-cut` (slice 031): a reopen may be cut anywhere in the open,
//!   crashed and retried (`audit_util::cut_opens`); a reopen after a
//!   cut open no longer counts as after process crashes only;
//! - `reorder`, `stale`, `torn-sector` (slice 031): device models on every
//!   `SimFs` of the run (G3, G4, G14);
//!
//! Slice 033 (WAL v2): the slice 031 tolerance of WAL v1 tail refusals
//! (ruling 1) is gone. Every reopen is paranoid, as the store's default,
//! and a refusal of a torn or stale unsynced WAL tail fails the seed: the
//! v2 synced-length watermark tells such a tail from damage by proof.
//!
//! Not honoured: `evict` (slice 031): no sync fails in this suite, so a
//! process image never holds a lost write to evict (its firing counter stays
//! 0).
//!
//! Not honoured: `faults`, `rot`, `full`. The suite's oracle checks the
//! manifest of each crash image against the cut point of a compaction
//! step; a one-off fault of any op kind, a flipped bit or a full disk
//! would need the oracles `crash.rs` and `table_cache_crash.rs` carry for
//! the same engine paths.

mod audit_util;
mod bg_util;
mod codec_knob;
mod compact_all_util;
mod flush_drop_util;
mod rdel_e2e_util;

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bg_util::HookFs;
use compact_all_util::*;
use flush_drop_util::{Model, diff, panic_text, rand_value, seeds, show};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::manifest::recover;
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

const CYCLES: u32 = 4;
const SEEDS_FOR_COUNTERS: usize = 20;

fn mode_of(seed: u64) -> Background {
    match seed % 3 {
        0 => Background::Manual,
        1 => Background::Inline,
        _ => Background::Threads,
    }
}

/// Slice CC (IL9+IL10 minor 7): `cycle` picks the layout under
/// `GLUON_CRASH_ILV=switch` ([`ilv_layout`]).
fn options(seed: u64, cycle: u32) -> Options {
    let mut r = SimRng::new(seed ^ 0x0023_C4A5);
    {
        let mut o = Options::legacy_runs();
        // Only `flush()` and `compact_all()` seal: the memtable never
        // fills by itself.
        o.memtable_bytes = 8 << 20;
        o.wal_segment_bytes = if r.chance(1, 2) {
            1024 + r.below(4096)
        } else {
            64 << 20
        };
        o.block_bytes = 128 + r.below(512) as usize;
        o.table_bytes = 1024 + r.below(2048);
        // L0 never triggers; level targets small, so `compact()` spreads
        // the data over L1 and L2.
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        o.level_base_bytes = (8 << 10) + r.below(8 << 10);
        o.level_multiplier = 8 + r.below(8);
        o.sync_writes = false;
        o.block_cache_bytes = if r.chance(1, 2) { 0 } else { 32 << 10 };
        o.background = mode_of(seed);
        o.max_imms = 8;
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

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![0xFF; 300],
    ];
    for i in 0..195 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// A point of step `s` (phase `s + 1`).
    Step(u64, Point),
    /// A point of the flush (phase 0).
    Flush(Point),
    /// A cut after this many mutating operations from the call's start.
    Ops(u64),
    None,
}

/// Point classes, for the counters.
const CLASSES: [&str; 4] = ["merge", "before edit", "after edit", "deleting inputs"];

fn class(p: Point) -> usize {
    match p {
        Point::OutputAppend(_) | Point::OutputSync => 0,
        Point::DirSync | Point::EditAppend => 1,
        Point::EditSync | Point::FirstRemove => 2,
        Point::Remove(_) | Point::RemoveDirSync => 3,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    PowerLoss,
    Process,
    ProcessThenPowerLoss,
}

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    /// `fired[step][class]`, steps 0 and 1 (deeper steps count as 1).
    fired: [[u64; 4]; 2],
    flush_cuts: u64,
    ops_cuts: u64,
    none: u64,
    /// Fired cuts at the first directory sync of a step's deletions, and
    /// at the last.
    delete_syncs: [u64; 2],
    /// Faults whose call had D >= 2 (two steps or more).
    multi_step: u64,
    ends: [u64; 3],
    completed: u64,
    snapshot_reads: u64,
}

impl Counters {
    fn add(&mut self, o: &Counters) {
        for s in 0..2 {
            for c in 0..4 {
                self.fired[s][c] += o.fired[s][c];
            }
        }
        for i in 0..3 {
            self.ends[i] += o.ends[i];
        }
        for i in 0..2 {
            self.delete_syncs[i] += o.delete_syncs[i];
        }
        self.flush_cuts += o.flush_cuts;
        self.ops_cuts += o.ops_cuts;
        self.none += o.none;
        self.multi_step += o.multi_step;
        self.completed += o.completed;
        self.snapshot_reads += o.snapshot_reads;
    }
}

/// What the image's manifest must show after an aimed cut.
#[derive(Debug, Clone)]
enum Expect {
    /// The step did not commit: its inputs all listed, no output.
    NotApplied {
        inputs: BTreeSet<u64>,
        outputs: BTreeSet<u64>,
    },
    /// The step committed: its outputs listed in `level`, no input, levels
    /// above `level` empty.
    Applied {
        inputs: BTreeSet<u64>,
        outputs: BTreeSet<u64>,
        level: usize,
    },
    Either,
}

/// The inputs of step `s`, in the groups they must be deleted in (slice
/// RPR-1): the oldest data first, so L(s+1)'s tables, then L(s)'s; the
/// tables of L0, which may overlap, one by one, the oldest first.
///
/// `before` is the levels when the call began. L(s) also holds what phase
/// `s` created: the flush's table in L0, or the previous step's outputs (a
/// step takes every table of its two levels, so none of `before`'s L(s) is
/// left past step 0). L0 tables come from flushes only, one each, numbered
/// in flush order: a lower number is an older table.
fn step_groups(ph: &Phases, s: u64, before: &[Vec<u64>]) -> Vec<BTreeSet<u64>> {
    let level = s as usize;
    let at = |l: usize| before.get(l).cloned().unwrap_or_default();
    let mut groups = vec![BTreeSet::from_iter(at(level + 1))];
    let mut upper = BTreeSet::from_iter(ph.created_in(s));
    if level == 0 {
        upper.extend(at(0));
        groups.extend(upper.into_iter().map(|n| BTreeSet::from([n])));
    } else {
        groups.push(upper);
    }
    groups.retain(|g| !g.is_empty());
    groups
}

/// The tables removed during phase `e`, split at the syncs of the store
/// directory.
fn removed_groups(ph: &Phases, e: u64) -> Vec<BTreeSet<u64>> {
    let mut groups = vec![BTreeSet::new()];
    for (_, k, path) in ph.log.iter().filter(|(p, _, _)| *p == e) {
        if *k == "remove" && bg_util::is_table(path) {
            groups.last_mut().unwrap().insert(table_number(path));
        } else if *k == "sync_dir" && path.as_path() == dir() {
            groups.push(BTreeSet::new());
        }
    }
    groups.retain(|g| !g.is_empty());
    groups
}

struct Run {
    seed: u64,
    rng: SimRng,
    u: Vec<Vec<u8>>,
    sim: SimFs,
    fs: Arc<HookFs>,
    db: Option<Db>,
    states: Vec<Model>,
    /// `seqs[i]`: the largest seq returned by a write up to `states[i]`.
    seqs: Vec<Seq>,
    lo: usize,
    acked: usize,
    snaps: Vec<(Snapshot, usize)>,
    cycle: u32,
    trail: Vec<String>,
    c: Counters,
    /// Slice 030/031: the opt-in knobs.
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
            rng: SimRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0023),
            u: universe(),
            sim,
            fs,
            db: None,
            states: vec![Model::new()],
            seqs: vec![0],
            lo: 0,
            acked: 0,
            snaps: Vec::new(),
            cycle: 0,
            trail: Vec::new(),
            c: Counters::default(),
        }
    }

    fn raw(&self) -> Arc<dyn Fs> {
        Arc::new(self.sim.clone())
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
            self.trail[n.saturating_sub(12)..].join(", ")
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

    fn hi(&self) -> usize {
        self.states.len() - 1
    }

    // -- open ---------------------------------------------------------------

    fn open_and_check(&mut self, only_process_crashes: bool) {
        // Slice 031 (`open-cut`): the open may be cut anywhere and crashed
        // (perhaps by a power loss) before it is retried.
        let o = options(self.seed, self.cycle);
        let mut img = self.sim.clone();
        let cuts = audit_util::cut_opens(&self.knobs, &mut img, &mut self.rng, |f| {
            Db::open(Arc::new(f.clone()), dir(), o.clone())
        });
        if cuts > 0 {
            self.note(format!("{cuts} cut opens"));
            self.sim = img;
            self.fs = HookFs::over(&self.sim);
        }
        let only_process_crashes = only_process_crashes && cuts == 0;
        // Slice 033: paranoid, with no WAL v1 tail tolerance.
        let fs: Arc<dyn Fs> = self.fs.clone();
        let db = Db::open(fs, dir(), audit_util::paranoid(o.clone(), true))
            .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx()));
        let got = db
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{}: scan after reopen: {e}", self.ctx()));
        let hi = self.hi();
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
                    "{}: recovered store is no state in {lo}..={hi}: lost or resurrected data \
                     (vs newest: {})",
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
        verify_if_ilv(&db, &self.ctx());
        let floor = self.seqs[k];
        let model = self.states[k].clone();
        self.states = vec![model];
        self.seqs = vec![floor];
        self.lo = 0;
        self.acked = 0;
        self.db = Some(db);
        // The next seq is above every write the recovered state holds.
        let probe = self.u[5].clone();
        let v = b"probe".to_vec();
        let s = self
            .db()
            .put(&probe, &v)
            .unwrap_or_else(|e| panic!("{}: first write after reopen: {e}", self.ctx()));
        assert!(
            s > floor,
            "{}: first seq {s} after reopen is not above {floor}",
            self.ctx()
        );
        let mut m = self.current().clone();
        m.insert(probe, v);
        self.states.push(m);
        self.seqs.push(s);
    }

    /// `Threads` only: a clean close, and a reopen with level targets no
    /// level reaches, so that no background compaction runs during the
    /// faulted call. (The slot is claimed per step, so a triggered
    /// compaction may legitimately run between two steps; it would add an
    /// edit and shift the phases the hook aims at.) Snapshots do not
    /// survive it. The next crash reopens with the seed's options.
    fn reopen_quiet(&mut self) {
        self.note("reopen with quiet targets");
        self.snaps.clear();
        let db = self.db.take().expect("open");
        db.close()
            .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx()));
        let opts = {
            let mut o = options(self.seed, self.cycle);
            o.level_base_bytes = 1 << 40;
            o
        };
        let fs: Arc<dyn Fs> = self.fs.clone();
        self.db = Some(
            Db::open(fs, dir(), opts)
                .unwrap_or_else(|e| panic!("{}: quiet reopen: {e}", self.ctx())),
        );
        self.check_latest("after a clean reopen");
    }

    // -- ops ----------------------------------------------------------------

    fn write(&mut self, sync: bool) {
        let mut b = WriteBatch::new();
        let mut after = self.current().clone();
        let n = 1 + self.rng.below(4);
        for _ in 0..n {
            let k = self.u[self.rng.below(self.u.len() as u64) as usize].clone();
            if self.rng.chance(3, 4) {
                // Slice CE: `GLUON_CRASH_CODEC` adds compressible
                // candidates.
                let v = codec_knob::value(&mut self.rng, rand_value);
                b.put(&k, &v);
                after.insert(k, v);
            } else {
                b.delete(&k);
                after.remove(&k);
            }
        }
        let s = self
            .db()
            .write(&b, sync)
            .unwrap_or_else(|e| panic!("{}: write: {e}", self.ctx()));
        self.states.push(after);
        self.seqs.push(s);
        self.acked = self.hi();
        if sync {
            self.lo = self.acked;
        }
    }

    fn writes(&mut self, n: u64) {
        for _ in 0..n {
            let sync = self.rng.chance(1, 6);
            self.write(sync);
        }
    }

    fn snapshot_reads(&mut self) {
        for (snap, idx) in &self.snaps {
            let want = pairs_of(&self.states[*idx]);
            let got = self
                .db()
                .scan_at(snap, b"", None, usize::MAX)
                .unwrap_or_else(|e| panic!("{}: scan_at: {e}", self.ctx()));
            if got != want {
                panic!(
                    "{}: snapshot at {} (state {idx}): {}",
                    self.ctx(),
                    snap.seq(),
                    diff(&got, &want)
                );
            }
            self.c.snapshot_reads += 1;
        }
    }

    fn check_latest(&self, what: &str) {
        let got = self
            .db()
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{}: {what}: scan: {e}", self.ctx()));
        let want = pairs_of(self.current());
        if got != want {
            panic!("{}: {what}: {}", self.ctx(), diff(&got, &want));
        }
    }

    /// A `compact_all` that must complete: every write is durable, the
    /// data unchanged, and (outside `Threads`, where a worker may move the
    /// bottom level on) the tables in one level.
    fn compact_all_ok(&mut self) {
        self.note("compact_all");
        self.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{}: compact_all: {e}", self.ctx()));
        self.lo = self.hi();
        self.c.completed += 1;
        self.check_latest("after compact_all");
        self.snapshot_reads();
        if mode_of(self.seed) != Background::Threads {
            let s = self.db().shape();
            assert!(
                non_empty(&s).len() <= 1 && s.tables.first().copied().unwrap_or(0) == 0,
                "{}: compact_all left more than one level: {s:?}",
                self.ctx()
            );
        }
    }

    fn random_ops(&mut self, n: u64) {
        for _ in 0..n {
            match self.rng.below(100) {
                0..=64 => {
                    let sync = self.rng.chance(1, 5);
                    self.write(sync);
                }
                65..=72 => {
                    if self.snaps.len() < 3 {
                        self.note("snapshot");
                        let s = self.db().snapshot();
                        self.snaps.push((s, self.hi()));
                    }
                }
                73..=79 => {
                    if !self.snaps.is_empty() {
                        self.note("drop snapshot");
                        let i = self.rng.below(self.snaps.len() as u64) as usize;
                        self.snaps.remove(i);
                    }
                }
                80..=84 => self.snapshot_reads(),
                85..=91 => {
                    self.note("flush");
                    self.db()
                        .flush()
                        .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx()));
                    self.lo = self.hi();
                }
                92..=97 => {
                    self.note("compact");
                    self.db()
                        .compact()
                        .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx()));
                    self.lo = self.hi();
                }
                _ => self.compact_all_ok(),
            }
        }
    }

    // -- the fault ----------------------------------------------------------

    fn pick_point(&mut self) -> Point {
        match self.rng.below(10) {
            0 | 1 => Point::OutputAppend(self.rng.below(12)),
            2 => Point::OutputSync,
            3 => Point::DirSync,
            4 => Point::EditAppend,
            5 => Point::EditSync,
            6 => Point::FirstRemove,
            7 | 8 => Point::Remove(1 + self.rng.below(6)),
            _ => Point::RemoveDirSync,
        }
    }

    fn pick_plan(&mut self, d: u64) -> Plan {
        match self.rng.below(20) {
            0..=13 => {
                // Steps past the first and second are rarer; weight 0 and 1.
                let s = if d >= 2 && self.rng.chance(1, 2) {
                    1 + self.rng.below(d - 1)
                } else {
                    0
                };
                let p = self.pick_point();
                Plan::Step(s, p)
            }
            14 => {
                let p = match self.rng.below(3) {
                    0 => Point::OutputAppend(self.rng.below(4)),
                    1 => Point::EditAppend,
                    _ => Point::EditSync,
                };
                Plan::Flush(p)
            }
            15..=17 => Plan::Ops(self.rng.below(60)),
            _ => Plan::None,
        }
    }

    /// Settles the store, adds L0 tables and a memtable, then runs
    /// `compact_all` with the planned fault.
    fn faulty_compact_all(&mut self) {
        self.note("settle");
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx()));
        if mode_of(self.seed) == Background::Threads {
            self.reopen_quiet();
        }
        for _ in 0..self.rng.below(3) {
            let n = 5 + self.rng.below(30);
            self.writes(n);
            self.db()
                .flush()
                .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx()));
            self.lo = self.hi();
        }
        let n = 1 + self.rng.below(30);
        self.writes(n);
        self.snapshot_reads();

        let shape = self.db().shape();
        let d = target_level(&shape, true).expect("the memtable holds writes") as u64;
        if d >= 2 {
            self.c.multi_step += 1;
        }
        let before = numbers_by_level(&self.raw());
        let plan = self.pick_plan(d);
        // Every other cut at a directory sync of the deletions waits for the
        // last one. Not drawn from `rng`, so the seeds replay as before.
        let last_sync = matches!(plan, Plan::Step(_, Point::RemoveDirSync))
            && (self.seed + u64::from(self.cycle)) % 2 == 1;
        self.note(format!(
            "compact_all with {plan:?}{} (D {d}, {:?})",
            if last_sync { " (the last)" } else { "" },
            shape.tables
        ));

        let aim = match plan {
            Plan::Step(s, p) => Some((s + 1, p)),
            Plan::Flush(p) => Some((0, p)),
            Plan::Ops(_) | Plan::None => None,
        };
        let phases = Arc::new(Mutex::new(Phases::default()));
        let fired = Arc::new(AtomicBool::new(false));
        {
            let (phases, fired, sim) = (Arc::clone(&phases), Arc::clone(&fired), self.sim.clone());
            let before = before.clone();
            self.fs.set_hook(move |ev| {
                if fired.load(Ordering::SeqCst) {
                    return Ok(());
                }
                let mut ph = phases.lock().unwrap_or_else(|e| e.into_inner());
                let mut hit = ph.on(ev, aim);
                if let (true, true, Some((e, _))) = (hit, last_sync, aim) {
                    let inputs: usize = step_groups(&ph, e - 1, &before)
                        .iter()
                        .map(|g| g.len())
                        .sum();
                    hit = ph.removed_in(e + 1).len() >= inputs;
                }
                drop(ph);
                if hit {
                    fired.store(true, Ordering::SeqCst);
                    sim.cut_power();
                }
                Ok(())
            });
        }
        if let Plan::Ops(k) = plan {
            self.sim.cut_power_after(k);
        }
        let r = self.db().compact_all();
        self.fs.clear_hook();
        if !self.sim.is_powered_off() {
            // Disarm an op-count cut the call did not reach.
            self.sim.cut_power_after(u64::MAX);
        }
        let ph = phases.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let fired = fired.load(Ordering::SeqCst);

        let mut expect = Expect::Either;
        if let Some((e, p)) = aim {
            if fired {
                match plan {
                    Plan::Step(s, _) => {
                        self.c.fired[s.min(1) as usize][class(p)] += 1;
                        if p == Point::RemoveDirSync {
                            self.c.delete_syncs[usize::from(last_sync)] += 1;
                        }
                    }
                    _ => self.c.flush_cuts += 1,
                }
                assert!(
                    r.is_err(),
                    "{}: compact_all returned Ok after the power cut at {plan:?}",
                    self.ctx()
                );
            } else {
                let created = ph.created_in(e);
                let allowed = match p {
                    Point::OutputAppend(_) | Point::Remove(_) => true,
                    Point::OutputSync | Point::DirSync => created.is_empty(),
                    _ => false,
                };
                assert!(
                    allowed,
                    "{}: compact_all never reached its cut {plan:?} (D {d}): {r:?}; log {}",
                    self.ctx(),
                    show_log(&ph.log)
                );
            }
            if let Plan::Step(s, _) = plan {
                expect = self.check_step_log(&ph, s, (e, p), last_sync, fired, &before);
            }
        } else if let Plan::Ops(_) = plan {
            if self.sim.is_powered_off() {
                self.c.ops_cuts += 1;
            }
        } else {
            self.c.none += 1;
        }

        match r {
            Ok(()) => {
                assert!(
                    !self.sim.is_powered_off(),
                    "{}: compact_all returned Ok with the power cut ({plan:?})",
                    self.ctx()
                );
                self.lo = self.hi();
                self.c.completed += 1;
                self.check_latest("after compact_all");
                self.snapshot_reads();
            }
            Err(e) => {
                assert!(
                    self.sim.is_powered_off(),
                    "{}: compact_all failed with power on: {e}",
                    self.ctx()
                );
                if matches!(plan, Plan::Step(..)) && fired {
                    // The flush (phase 0) committed before any step ran.
                    self.lo = self.hi();
                }
            }
        }
        self.crash_and_check(expect);
    }

    /// The hook's log of a step cut: rule 3, and the inputs of the step.
    /// Returns what the crash image's manifest must show.
    fn check_step_log(
        &self,
        ph: &Phases,
        s: u64,
        (e, p): (u64, Point),
        last_sync: bool,
        fired: bool,
        before: &[Vec<u64>],
    ) -> Expect {
        let ctx = format!("{}: step {s} cut at {p:?}", self.ctx());
        if !fired {
            return Expect::Either;
        }
        ph.check_rule_3(e, &ctx);
        // The step's inputs: every table of L(s) and of L(s+1) when it
        // began. L0 holds the flush's table (phase 0) too; a level above
        // the first step's output holds the previous step's outputs.
        let level = s as usize;
        let groups = step_groups(ph, s, before);
        let inputs: BTreeSet<u64> = groups.iter().flatten().copied().collect();
        let outputs: BTreeSet<u64> = ph.created_in(e).into_iter().collect();
        if p == Point::RemoveDirSync {
            let (sync, want) = if last_sync {
                ("last", &groups[..])
            } else {
                ("first", &groups[..1])
            };
            assert_eq!(
                removed_groups(ph, e + 1),
                want,
                "{ctx}: at the {sync} directory sync of the deletions, other tables are gone than \
                 the step's inputs (every table of L{level} and L{}) in delete order {groups:?}",
                level + 1
            );
        }
        if p.before_edit() {
            Expect::NotApplied { inputs, outputs }
        } else if p.after_edit() {
            Expect::Applied {
                inputs,
                outputs,
                level: level + 1,
            }
        } else {
            Expect::Either
        }
    }

    fn crash_and_check(&mut self, expect: Expect) {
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

        let raw = self.raw();
        let m = recover(&raw, dir())
            .unwrap_or_else(|e| panic!("{}: recover the image's manifest: {e}", self.ctx()));
        let listed: BTreeSet<u64> = m.levels.iter().flatten().map(|t| t.number).collect();
        match &expect {
            Expect::NotApplied { inputs, outputs } => {
                assert!(
                    inputs.is_subset(&listed),
                    "{}: cut before the step's edit, yet inputs {:?} are not in the manifest",
                    self.ctx(),
                    inputs.difference(&listed).collect::<Vec<_>>()
                );
                assert!(
                    outputs.is_disjoint(&listed),
                    "{}: cut before the step's edit, yet outputs are in the manifest",
                    self.ctx()
                );
            }
            Expect::Applied {
                inputs,
                outputs,
                level,
            } => {
                assert!(
                    inputs.is_disjoint(&listed),
                    "{}: cut after the step's synced edit, yet inputs {:?} are in the manifest",
                    self.ctx(),
                    inputs.intersection(&listed).collect::<Vec<_>>()
                );
                let at: BTreeSet<u64> = m
                    .levels
                    .get(*level)
                    .map(|l| l.iter().map(|t| t.number).collect())
                    .unwrap_or_default();
                assert!(
                    outputs.is_subset(&at),
                    "{}: cut after the step's synced edit, yet its outputs are not all in L{level}",
                    self.ctx()
                );
                for (l, tables) in m.levels.iter().enumerate().take(*level) {
                    assert!(
                        tables.is_empty(),
                        "{}: after step into L{level} committed, L{l} still holds {} tables",
                        self.ctx(),
                        tables.len()
                    );
                }
            }
            Expect::Either => {}
        }
        self.open_and_check(end == End::Process);
        // Strays (outputs no edit names, inputs an edit dropped) are gone.
        let raw = self.raw();
        if mode_of(self.seed) != Background::Threads {
            assert_eq!(
                table_file_numbers(&*raw),
                all_numbers(&raw),
                "{}: table files after reopen are not the manifest's",
                self.ctx()
            );
        }
        if self.rng.chance(1, 2) {
            self.compact_all_ok();
        }
    }

    fn run(mut self) -> Counters {
        self.open_and_check(true);
        for cycle in 0..CYCLES {
            self.cycle = cycle;
            let n = 40 + self.rng.below(80);
            self.random_ops(n);
            self.faulty_compact_all();
        }
        self.c
    }
}

fn pairs_of(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

#[test]
fn power_loss_at_every_point_of_a_multi_step_compact_all() {
    let seeds = seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 100);
    let mut total = Counters::default();
    codec_knob::begin();
    for &seed in &seeds {
        match catch_unwind(AssertUnwindSafe(|| Run::new(seed).run())) {
            Ok(c) => total.add(&c),
            Err(p) => panic!(
                "seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{} seeds: {total:?}", seeds.len(),);
    // Slice 031 (review L5): what the new knobs changed.
    eprintln!(
        "compact_all_crash: knob firings: {}",
        audit_util::knob_firings()
    );
    if seeds.len() >= SEEDS_FOR_COUNTERS {
        for (s, row) in total.fired.iter().enumerate() {
            for (c, n) in row.iter().enumerate() {
                assert!(
                    *n > 0,
                    "no cut fired at step {s}, class {:?}: {total:?}",
                    CLASSES[c]
                );
            }
        }
        assert!(total.multi_step > 0, "no fault had two steps: {total:?}");
        assert!(total.flush_cuts > 0, "no cut in the flush phase: {total:?}");
        assert!(total.ops_cuts > 0, "no op-count cut landed: {total:?}");
        assert!(
            total.none > 0,
            "no compact_all ran to completion in a fault: {total:?}"
        );
        for (i, n) in total.ends.iter().enumerate() {
            assert!(*n > 0, "no cycle ended in crash kind {i}: {total:?}");
        }
        assert!(total.snapshot_reads > 0, "no snapshot was read: {total:?}");
    }
    assert!(total.completed > 0, "no compact_all completed: {total:?}");
    codec_knob::end("power_loss_at_every_point_of_a_multi_step_compact_all");
}

// ---------------------------------------------------------------------------
// A deterministic case: `bottom` per step

/// Every key is deleted over a store in L1 and L2; `compact_all` is cut
/// right before step 1's edit. Step 0 (L0→L1) had L2 below its output, so
/// `bottom` was false and it must have kept every tombstone: the recovered
/// store reads no key, and L1 holds a tombstone for each.
#[test]
fn tombstones_over_deeper_data_survive_a_cut_between_steps() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        for crash_seed in 0..4u64 {
            let ctx = format!("{mode:?}, crash seed {crash_seed}");
            let sim = SimFs::new();
            let hook = HookFs::over(&sim);
            let opts = {
                let mut o = Options::legacy_runs();
                o.memtable_bytes = 8 << 20;
                o.block_bytes = 256;
                o.table_bytes = 1024;
                o.l0_compaction_trigger = 10_000;
                o.l0_stop_trigger = 10_000;
                // Slice 040: 16 times v1's 16 KiB, as the 1 KiB
                // `table_bytes` outputs are 16 KiB tables v2 (four pages
                // at least).
                o.level_base_bytes = 256 << 10;
                o.level_multiplier = 16;
                o.block_cache_bytes = 0;
                o.background = mode;
                o.max_imms = 8;
                o
            };
            let fs: Arc<dyn Fs> = hook.clone();
            let db = Db::open(Arc::clone(&fs), dir(), opts.clone()).unwrap();
            let u = keys(300);
            for (i, k) in u.iter().enumerate() {
                db.put(
                    k,
                    format!("value-{i:04}-..............................").as_bytes(),
                )
                .unwrap();
            }
            db.flush().unwrap();
            db.compact().unwrap();
            let s = db.shape();
            assert_eq!(non_empty(&s), [1, 2], "{ctx}: fixture: {s:?}");
            db.close().unwrap();
            // From here on no level reaches its target: no background
            // compaction runs between the steps or after the reopen, so
            // the phases are the call's own and the reopened store is
            // left as the crash left it.
            let opts = {
                let mut o = opts;
                o.level_base_bytes = 1 << 40;
                o
            };
            let db = Db::open(fs, dir(), opts.clone()).unwrap();
            for k in &u {
                db.delete(k).unwrap();
            }
            let phases = Arc::new(Mutex::new(Phases::default()));
            let fired = Arc::new(AtomicBool::new(false));
            {
                let (phases, fired, sim) = (Arc::clone(&phases), Arc::clone(&fired), sim.clone());
                // Phase 0 the flush, 1 step 0, 2 step 1.
                hook.set_hook(move |ev| {
                    if fired.load(Ordering::SeqCst) {
                        return Ok(());
                    }
                    let hit = phases
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .on(ev, Some((2, Point::EditAppend)));
                    if hit {
                        fired.store(true, Ordering::SeqCst);
                        sim.cut_power();
                    }
                    Ok(())
                });
            }
            let r = db.compact_all();
            hook.clear_hook();
            assert!(
                fired.load(Ordering::SeqCst),
                "{ctx}: step 1 never reached its edit"
            );
            assert!(r.is_err(), "{ctx}: compact_all returned Ok after the cut");
            drop(db);
            let mut rng = SimRng::new(crash_seed);
            let image = sim.crash(CrashKind::PowerLoss, &mut rng);
            let raw: Arc<dyn Fs> = Arc::new(image.clone());

            let m = recover(&raw, dir()).unwrap();
            assert!(
                m.levels.first().is_none_or(Vec::is_empty),
                "{ctx}: step 0's edit was synced; L0 must be empty"
            );
            let (l1, _) = level_entries(&raw, 1);
            let tombstones = l1.iter().filter(|v| v.value.is_none()).count();
            assert_eq!(
                tombstones,
                u.len(),
                "{ctx}: step 0 into L1, with L2 below, must keep a tombstone per key ({} \
                 entries in L1)",
                l1.len()
            );
            let db = Db::open(raw, dir(), opts).unwrap();
            let got = db.scan(b"", None, usize::MAX).unwrap();
            assert!(
                got.is_empty(),
                "{ctx}: {} deleted keys resurrected, first {}",
                got.len(),
                show(&got[0].0)
            );
            for k in &u {
                assert_eq!(db.get(k).unwrap(), None, "{ctx}: get {}", show(k));
            }
            db.compact_all().unwrap();
            assert!(
                db.shape().tables.iter().all(|n| *n == 0),
                "{ctx}: every version is droppable at the bottom: {:?}",
                db.shape()
            );
            assert!(db.put(b"x", b"y").is_ok(), "{ctx}: write");
        }
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `compact_all_crash`: `compact_all` with range deletes and the carry (no drop yet).
#[test]
fn range_deletes_compact_all_carry() {
    rdel_e2e_util::crash_cases::compact_all_carry();
}

// ---------------------------------------------------------------------------
// Slice 049e §5.7: compaction GC (new functions only; the cases live in
// `rdel_gc_util/crash_cases.rs`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

#[path = "rdel_gc_util/crash_cases.rs"]
mod rdel_gc_crash;

/// Slice 049e §5.7 `compact_all_crash`: `compact_all` that drops covered versions and floors, cut at every step; space checked after each `compact_all` with no snapshot.
#[test]
fn range_deletes_gc_compact_all_gc() {
    rdel_gc_crash::compact_all_gc();
}
