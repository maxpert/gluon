//! Slice 005 (engine), criteria 2 and 3 and the amendment's same-boot
//! sync-failure cycle: the model-based crash harness of
//! `the design notes` §P6, against the public `Db` API only.
//!
//! # The model
//!
//! Each crash cycle keeps the model state after every write it attempts:
//! `states[0]` is what the store held when the cycle began, and
//! `states[i]` is the state after the i-th attempted write (a batch is one
//! write). After a crash and reopen, the store must equal `states[k]` for
//! some `k` with `lo <= k <= hi`:
//!
//! - `hi` is the last attempted write, including one that returned `Err`
//!   because power was cut under it. A write that returned `Poisoned` was
//!   rejected and is not attempted.
//! - `lo` is the last acknowledged durable point: a write with `sync =
//!   true` (or `put`/`delete` with `sync_writes`) that returned `Ok`, a
//!   `flush()` that returned `Ok` (it syncs the old WAL segment, the table
//!   and the manifest edit), or a `sync_wal()` that returned `Ok`.
//! - A successful open makes what it recovered durable (it seals the WAL
//!   tail and installs a manifest), so the next cycle starts with `lo = 0`
//!   at the recovered state.
//! - Slice 014: when the only crashes since the cycle began are `Process`
//!   crashes (the cycle's end, and any crash during the reopen), every
//!   acknowledged write survives, synced or not: then `k >= acked`, the
//!   last write that returned `Ok`.
//!
//! # Faults
//!
//! Each cycle runs random ops: puts, deletes and batches with duplicate
//! keys, sync and non-sync, flush, compact, `sync_wal`, reads, scans and
//! snapshot reads, with small sizes so that flush, WAL rollover and
//! compaction happen often. A plan per cycle injects one fault:
//!
//! - a power cut after a random number of fs operations;
//! - a cut aimed at a write, a flush or a compaction (`cut_power_after(n)`
//!   with a small `n` just before the call);
//! - all syncs failing from some op on (`set_fail_syncs`);
//! - nothing: the cycle ends between ops.
//!
//! The cycle then ends in a `PowerLoss`, a `Process` crash, or a `Process`
//! crash followed by a `PowerLoss` of its image. Reopens are themselves cut
//! at random (a crash during open). After a `Process` crash, or after a
//! same-boot reopen following a sync failure, the next cycle ends in a power
//! loss, often with no ops at all: what the reopen recovered must survive.
//!
//! The fault classes (crash during a write, a flush, a compaction and an
//! open) and the end shapes are counted, and with 20 or more seeds every
//! one of them must occur.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 100), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed.
//!
//! Slice 030 knobs, all off by default (`GLUON_AUDIT_KNOBS`, see
//! `tests/audit_util/mod.rs`); with them off the harness runs exactly as
//! before:
//!
//! - `tears`: zero extension on power loss, partial process writes and
//!   counted `create_dir_all` on every `SimFs` of the run (G5, G6, G9);
//! - `open-cut`: an aimed open cut is drawn from the whole open, measured
//!   on a fork (G1), instead of its first 12 (16 for a first open) ops;
//! - `faults`: a cycle may arm one `fail_next` fault (any op kind, EIO or
//!   ENOSPC, short writes on), and so may a reopen (G2, G10). A fault that
//!   fires is handled like a sync failure: a runtime step poisons, an open
//!   fails; a failed read is just an error. After a fault on a sync (a
//!   writer's `sync`, `sync_file`, `sync_dir`) fires, the store is reopened
//!   only after a power loss: never in the same boot, never after a
//!   process crash alone (maintainer ruling, slice 030; see
//!   `audit_util`);
//! - `rot`: a crash may flip one synced bit of a store file (G8). The
//!   reopen may then fail with `Corruption`, or a read may, which ends the
//!   seed; a recovery may fall below `lo` only if the flip hit a WAL record
//!   that no later record's `synced_end` covers (slice 033), or a segment
//!   header (a gap no slice-030 fix closes: see `rot_loss_allowed`), and
//!   then only to the state before the rotted record's batch (`rot_floor`).
//!   The seed ends after the first rot is verified.
//! - `full` (slice 032; not part of `all`): a cycle may start by filling
//!   the disk (`audit_util::fill_disk`: a filler file of 1 B to 64 KiB, and
//!   the capacity set to what is held plus 0 to 16 KiB). A call that then
//!   fails for lack of space, with no other fault, must fail with
//!   `NoSpace` (or `Poisoned`, once the store is poisoned); it is handled
//!   as a fault that is not a sync's (the store poisons; a same-boot reopen
//!   is allowed). An open on the full disk may fail only with `NoSpace`;
//!   the harness then removes the filler and lifts the capacity
//!   (`audit_util::free_disk`), and the open must succeed. Every recovery
//!   is checked against the model as always, so no acknowledged write may
//!   be lost. Slice 031 (the 032 harness low): an open may also succeed
//!   over a `Read` fault on `CURRENT` that the read-back after a rename
//!   onto `CURRENT` ran out of space consumed, having released `RESERVE`
//!   (`audit_util::read_back_tolerance`), and nothing wider.
//!
//! Slice 033 (WAL v2): the slice 031 tolerance of WAL v1 tail refusals
//! (ruling 1) is gone. Every reopen is paranoid, as the store's default,
//! and a refusal of a torn or stale unsynced WAL tail fails the seed: the
//! v2 synced-length watermark tells such a tail from damage by proof.
//!
//! Slice 031 knobs (part of `all`, off by default), all honoured:
//!
//! - `reorder` (G3): a power loss keeps each pending directory operation
//!   independently, as far as their names allow;
//! - `stale` (G4): a power loss fills dropped regions with bytes of files
//!   deleted earlier, or noise;
//! - `evict` (G7): a process image, and a same-boot reopen after the
//!   fsyncgate-shaped sync failure, may evict what a failed sync lost; when
//!   a process image did evict pages of a WAL segment, the process-crash
//!   floor ("every acknowledged write") drops to the sync-acknowledged
//!   writes (`audit_util::process_floor_holds`, review L2);
//! - `torn-sector` (G14): a power loss may keep a prefix of a 512-byte
//!   sector, or keep and drop whole 4 KiB pages.
//!
//! Readings of the spec these tests rely on (see the slice report):
//! - `compact()` runs a compaction now when L0 holds a table, whether or
//!   not a trigger is reached; otherwise no crash would land in one.
//! - The very first open of a fresh store is cut too (maintainer reading
//!   7 in the slice file): with no `CURRENT` and no table, the store is new,
//!   so the reopen must give an empty, writable store.
//! - A write whose WAL sync fails is not visible to reads (it is never
//!   published); in the harness, where the failing sync may be a flush's,
//!   either the state before or after the failed write is accepted.

use std::collections::BTreeMap;
use std::env;
use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{CrashKind, Rot, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Error, Options, Snapshot, WriteBatch};

mod audit_util;
mod codec_knob;
mod rdel_e2e_util;

use audit_util::{
    FaultPlan, Knobs, ReserveTolerance, check_failed_open, current_rename_rejections, disk_filled,
    evict_same_boot, fill_disk, free_disk, is_no_space, open_ops, paranoid, process_floor_holds,
    read_back_tolerance, reserve_absent_or_partial, reserve_full_size, reserve_len, reserve_size,
    reserve_tolerance,
};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

const DIR: &str = "/db";
/// Crashes per seed (the criterion asks for at least 3).
const CRASHES_PER_SEED: u32 = 4;
/// Cycles per seed, counting same-boot reopens that are not crashes.
const MAX_CYCLES: u32 = 10;
const MAX_OPS_PER_CYCLE: u64 = 160;
const MAX_LIVE_SNAPSHOTS: usize = 4;
/// Below this many seeds the fault-class counters are not asserted.
const SEEDS_FOR_COUNTERS: usize = 20;

// ---------------------------------------------------------------------------
// Seeds

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(100);
    (0..n).collect()
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed and collects its results; a failure names the
/// seed and how to replay it.
fn for_each_seed<T>(test: &str, f: impl Fn(u64) -> T) -> Vec<T> {
    let mut out = Vec::new();
    codec_knob::begin();
    for seed in seeds() {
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

// ---------------------------------------------------------------------------
// Model and data

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn model_scan(m: &Model, start: &[u8], end: Option<&[u8]>, limit: usize) -> Pairs {
    if end.is_some_and(|e| e <= start) {
        return Vec::new();
    }
    let hi = match end {
        Some(e) => Bound::Excluded(e),
        None => Bound::Unbounded,
    };
    m.range::<[u8], _>((Bound::Included(start), hi))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn diff(got: &Pairs, want: &Pairs) -> String {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!("got {} pairs, want {}", got.len(), want.len())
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
            _ => 1 + rng.below(40),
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

/// A batch of 1 to 8 ops, duplicates likely, and the model after it.
fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> (WriteBatch, Model) {
    let mut b = WriteBatch::new();
    let mut after = m.clone();
    for _ in 0..1 + rng.below(8) {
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

/// Small sizes, varied per seed, so that flush, WAL rollover and compaction
/// happen often.
fn options(seed: u64) -> Options {
    let mut r = SimRng::new(seed ^ 0x0505_0505);
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1024 + r.below(3072) as usize;
        o.wal_segment_bytes = 1024 + r.below(4096);
        o.block_bytes = 128 + r.below(512) as usize;
        o.table_bytes = 1024 + r.below(3072);
        o.l0_compaction_trigger = 2 + r.below(3) as usize;
        o.level_base_bytes = 4096 + r.below(8192);
        o.level_multiplier = 2 + r.below(3);
        o.sync_writes = r.chance(1, 2);
        o.value_layout = value_layout(seed, 0);
        codec_knob::apply(&mut o, 0);
        o
    }
}

/// IL4 (design 06 §I.8): `GLUON_CRASH_ILV=<max_back>` runs the harness
/// with `value_layout: Interleaved { max_back }` (the Small run of slice
/// IL4); unset, `Runs`, as before.
///
/// IL9+IL10 (§I.4.5, §I.8 IL10): `GLUON_CRASH_ILV=switch` switches the
/// layout between flushes: every open of cycle `c` (the first open is
/// cycle 0) uses `Runs` when `c` is even and `Interleaved { max_back }`
/// when it is odd, `max_back` = 1 + seed mod 16, so a store holds both
/// kinds of table and compactions convert them. With either setting
/// every recovery must also verify clean (`Db::verify`, unless a rot
/// ended the seed).
fn value_layout(seed: u64, cycle: u32) -> gluon_storage::db::ValueLayout {
    use gluon_storage::db::ValueLayout;
    match env::var("GLUON_CRASH_ILV") {
        Ok(s) if s.trim() == "switch" => {
            if cycle.is_multiple_of(2) {
                ValueLayout::Runs
            } else {
                ValueLayout::Interleaved {
                    max_back: 1 + (seed % 16) as u8,
                }
            }
        }
        Ok(s) => ValueLayout::Interleaved {
            max_back: s
                .trim()
                .parse()
                .expect("GLUON_CRASH_ILV must be a max_back (1..=16) or `switch`"),
        },
        Err(_) => ValueLayout::Runs,
    }
}

/// IL9+IL10: whether `GLUON_CRASH_ILV` is set (every recovery verifies).
fn ilv_knob() -> bool {
    env::var_os("GLUON_CRASH_ILV").is_some()
}

fn open_on(fs: &SimFs, opts: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts)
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

fn random_end(rng: &mut SimRng) -> End {
    match rng.below(3) {
        0 => End::PowerLoss,
        1 => End::Process,
        _ => End::ProcessThenPowerLoss,
    }
}

// ---------------------------------------------------------------------------
// Counters

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    /// A write (`write`, `put`, `delete`) returned `Err` under a power cut.
    crash_in_write: u64,
    /// `flush()` returned `Err` under a power cut.
    crash_in_flush: u64,
    /// `compact()` returned `Err` under a power cut.
    crash_in_compact: u64,
    /// `Db::open` was cut, on a store whose first open had completed.
    crash_in_open: u64,
    /// The first `Db::open` of a fresh store was cut (reading 7).
    crash_in_first_open: u64,
    /// Some other call (a read, `sync_wal`) was the first to see the cut.
    crash_in_other: u64,
    /// The cycle ended between ops.
    crash_between_ops: u64,
    end_power_loss: u64,
    end_process: u64,
    end_process_then_power_loss: u64,
    /// A sync failure surfaced as an error.
    sync_failure: u64,
    /// ... and the store was reopened in the same boot, with no crash.
    sync_failure_same_boot: u64,
    /// ... and a later cycle of that boot ended in a power loss.
    same_boot_then_power_loss: u64,
    /// A cycle with no ops after a reopen, ended by a power loss.
    reopen_then_power_loss: u64,
    /// Slice 014: a recovery after process crashes only, with acknowledged
    /// unsynced writes (`acked > lo`) that therefore had to survive.
    process_crash_unsynced_acks: u64,
    /// Slice 030 (knobs, not asserted): a runtime fault fired.
    fault_in_run: u64,
    /// ... an open fault fired and the open failed.
    fault_in_open: u64,
    /// ... an open fault (`StorageFull` on an append, a hand-over, a
    /// create, a rename or a directory creation) fired and the open
    /// succeeded by releasing `RESERVE` and rerunning (slice 032,
    /// maintainer ruling 4' (a), review round 1 finding 4).
    fault_in_open_reserve_released: u64,
    /// Slice 031: ... over a fault the `CURRENT` read-back consumed
    /// (`audit_util::read_back_tolerance`).
    fault_in_open_read_back: u64,
    /// ... an open fault (`StorageFull` on an append, a hand-over, a create
    /// or a sync) fired on a reserve file and the open succeeded without it
    /// (ruling 4' (b), review round 1 finding 5; see
    /// `audit_util::reserve_tolerance`).
    fault_in_open_reserve_missing: u64,
    /// ... and a later open with free space and no fault recreated it at
    /// full size.
    reserve_recreated: u64,
    /// ... a rot was applied; and of those, the reopen or a read refused it.
    rot: u64,
    rot_refused: u64,
    /// Slice 032 (`full` knob, not asserted): a cycle filled the disk; a
    /// call failed for lack of space; an open found no space and the
    /// filler was removed.
    full_fill: u64,
    full_hit: u64,
    full_freed: u64,
}

impl Counters {
    fn add(&mut self, o: &Counters) {
        self.crash_in_write += o.crash_in_write;
        self.crash_in_flush += o.crash_in_flush;
        self.crash_in_compact += o.crash_in_compact;
        self.crash_in_open += o.crash_in_open;
        self.crash_in_first_open += o.crash_in_first_open;
        self.crash_in_other += o.crash_in_other;
        self.crash_between_ops += o.crash_between_ops;
        self.end_power_loss += o.end_power_loss;
        self.end_process += o.end_process;
        self.end_process_then_power_loss += o.end_process_then_power_loss;
        self.sync_failure += o.sync_failure;
        self.sync_failure_same_boot += o.sync_failure_same_boot;
        self.same_boot_then_power_loss += o.same_boot_then_power_loss;
        self.reopen_then_power_loss += o.reopen_then_power_loss;
        self.process_crash_unsynced_acks += o.process_crash_unsynced_acks;
        self.fault_in_run += o.fault_in_run;
        self.fault_in_open += o.fault_in_open;
        self.fault_in_open_reserve_released += o.fault_in_open_reserve_released;
        self.fault_in_open_read_back += o.fault_in_open_read_back;
        self.fault_in_open_reserve_missing += o.fault_in_open_reserve_missing;
        self.reserve_recreated += o.reserve_recreated;
        self.rot += o.rot;
        self.rot_refused += o.rot_refused;
        self.full_fill += o.full_fill;
        self.full_hit += o.full_hit;
        self.full_freed += o.full_freed;
    }
}

// ---------------------------------------------------------------------------
// The harness

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Write,
    Flush,
    Compact,
    SyncWal,
    Other,
}

/// How a run of ops ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Go,
    /// Power is off.
    Crashed,
    /// An op failed while syncs fail; `write` if it was a write.
    SyncFailed {
        write: bool,
    },
}

#[derive(Debug, Clone, Copy)]
enum Plan {
    None,
    Cut {
        at: u64,
        n: u64,
    },
    AimWrite {
        at: u64,
    },
    AimFlush {
        at: u64,
    },
    AimCompact {
        at: u64,
    },
    SyncFail {
        at: u64,
    },
    /// Slice 030 (`faults` knob): arm one `fail_next` fault.
    Fault {
        at: u64,
        plan: FaultPlan,
    },
}

enum Op {
    Write {
        batch: WriteBatch,
        sync: bool,
        after: Model,
    },
    Put {
        key: Vec<u8>,
        value: Vec<u8>,
    },
    Delete {
        key: Vec<u8>,
    },
    Flush,
    Compact,
    SyncWal,
    Check,
    Scan,
    SnapTake,
    SnapRead,
    SnapDrop,
    Cut(u64),
}

struct Run {
    rng: SimRng,
    seed: u64,
    u: Vec<Vec<u8>>,
    fs: SimFs,
    db: Option<Db>,
    /// `states[0]` is the cycle's base; `states[i]` follows attempted write i.
    states: Vec<Model>,
    /// `seqs[i]`: the largest seq returned by a write up to `states[i]`.
    seqs: Vec<Seq>,
    lo: usize,
    /// Slice 014: the last state an acknowledged write produced.
    acked: usize,
    /// Slice 014: `Some(acked)` while every crash since the cycle began was
    /// a `Process` crash, so every acknowledged write must be recovered.
    process_floor: Option<usize>,
    /// The last seq returned in this `Db` session.
    session_seq: Option<Seq>,
    /// Seqs after a reopen must be above this.
    floor: Seq,
    snaps: Vec<(Snapshot, usize)>,
    sync_failing: bool,
    /// A write returned `Ok` while syncs fail, so unsynced data exists.
    unsynced_since_fail: bool,
    cycle: u32,
    op: u64,
    trail: Vec<String>,
    c: Counters,
    /// Slice 030: the opt-in knobs.
    knobs: Knobs,
    /// Slice 030: a `fail_next` fault is armed on `fs` this cycle.
    fault_armed: bool,
    /// Slice 030: `fs.faults_fired()` when it was armed (the count is
    /// cumulative over a boot).
    fault_base: u64,
    /// Slice 030: the armed fault fails a sync (`FaultPlan::fails_sync`).
    fault_sync: bool,
    /// Slice 030: the rot the last crash applied, if any, and whether a
    /// recovery below `lo` is then allowed.
    rot: Option<(Rot, bool)>,
    /// Slice 031: the rotted WAL segment's bytes before the flip, to judge
    /// the rot again after a later crash (see [`Run::rejudge_rot`]).
    rot_before: Option<Vec<u8>>,
    /// Slice 031 final review: the seq of the first op of the first record
    /// an allowed rot loss may drop (the rotted record R, or the segment's
    /// first record for a rot in its header); `None` if it can drop none.
    /// The loss excuses R and what follows it, never a write acknowledged
    /// before R's batch ([`Run::rot_floor`]).
    rot_seq: Option<Seq>,
    /// Slice 030: the seed ended on a rot that was detected.
    rot_ended: bool,
    /// Slice 032: `fs.full_rejections()` when the store last opened.
    full_base: u64,
    /// Slice 032 (ruling 4' (b)): an open succeeded without `RESERVE`
    /// after a fault on it; the next open with free space and no fault
    /// must recreate it at full size.
    reserve_due: bool,
}

impl Run {
    fn new(seed: u64) -> Run {
        let knobs = Knobs::from_env();
        Run {
            rng: SimRng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xC4A5),
            seed,
            u: universe(),
            fs: knobs.sim(),
            db: None,
            states: vec![Model::new()],
            seqs: vec![0],
            lo: 0,
            acked: 0,
            process_floor: None,
            session_seq: None,
            floor: 0,
            snaps: Vec::new(),
            sync_failing: false,
            unsynced_since_fail: false,
            cycle: 0,
            op: 0,
            trail: Vec::new(),
            c: Counters::default(),
            knobs,
            fault_armed: false,
            fault_base: 0,
            fault_sync: false,
            rot: None,
            rot_before: None,
            rot_seq: None,
            rot_ended: false,
            full_base: 0,
            reserve_due: false,
        }
    }

    /// Slice 032 (`full` knob): the disk ran out of space since the store
    /// opened.
    fn full_fired(&self) -> bool {
        self.knobs.full && self.fs.full_rejections() > self.full_base
    }

    /// Slice 032 (`full` knob): may fill the disk at the start of a cycle.
    fn maybe_fill(&mut self) {
        if !self.knobs.full || disk_filled(&self.fs) || !self.rng.chance(1, 3) {
            return;
        }
        let len = 1 + self.rng.below(64 << 10);
        let free = self.rng.below(16 << 10);
        self.note(format!("disk filled: filler {len} B, {free} B free"));
        fill_disk(&self.fs, len, free);
        self.c.full_fill += 1;
    }

    /// Slice 030: whether an armed fault has fired on `fs`.
    fn fault_fired(&self) -> bool {
        self.fault_armed && self.fs.faults_fired() > self.fault_base
    }

    /// Slice 030: an armed fault on a sync has fired on `fs`: the store
    /// must not reopen before a power loss (maintainer ruling).
    fn sync_fault_fired(&self) -> bool {
        self.fault_sync && self.fault_fired()
    }

    /// Slice 030: where an aimed open cut lands: within the first `fixed`
    /// ops, or (`open-cut` knob) anywhere in the open, measured on a fork.
    fn open_cut(&mut self, img: &SimFs, fixed: u64) -> u64 {
        if !self.knobs.open_cut {
            return self.rng.below(fixed);
        }
        let opts = self.opts();
        let total = open_ops(img, |f| open_on(f, opts).is_ok());
        self.rng.below(total + 1)
    }

    fn opts(&self) -> Options {
        let mut o = options(self.seed);
        o.value_layout = value_layout(self.seed, self.cycle);
        codec_knob::apply(&mut o, self.cycle);
        o
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("store is open")
    }

    fn ctx(&self) -> String {
        let n = self.trail.len();
        let recent = self.trail[n.saturating_sub(8)..].join(", ");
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

    // -- ops ----------------------------------------------------------------

    fn write_op(&mut self, sync: bool) -> Op {
        let (batch, after) = rand_batch(&mut self.rng, &self.u, self.states.last().unwrap());
        Op::Write { batch, sync, after }
    }

    fn random_op(&mut self) -> Op {
        match self.rng.below(100) {
            0..=27 => {
                let k = rand_key(&mut self.rng, &self.u);
                let v = rand_value(&mut self.rng);
                let mut after = self.current().clone();
                let mut batch = WriteBatch::new();
                batch.put(&k, &v);
                after.insert(k, v);
                let sync = self.rng.chance(1, 4);
                Op::Write { batch, sync, after }
            }
            28..=37 => {
                let k = rand_key(&mut self.rng, &self.u);
                let mut after = self.current().clone();
                let mut batch = WriteBatch::new();
                batch.delete(&k);
                after.remove(&k);
                let sync = self.rng.chance(1, 4);
                Op::Write { batch, sync, after }
            }
            38..=53 => {
                let sync = self.rng.chance(1, 4);
                self.write_op(sync)
            }
            54..=56 => Op::Put {
                key: rand_key(&mut self.rng, &self.u),
                value: rand_value(&mut self.rng),
            },
            57..=59 => Op::Delete {
                key: rand_key(&mut self.rng, &self.u),
            },
            60..=64 => Op::Flush,
            65..=68 => Op::Compact,
            69..=70 => Op::SyncWal,
            71..=78 => Op::Check,
            79..=85 => Op::Scan,
            86..=90 => Op::SnapTake,
            91..=95 => Op::SnapRead,
            _ => Op::SnapDrop,
        }
    }

    fn pick_plan(&mut self, n_ops: u64) -> Plan {
        if n_ops == 0 {
            return Plan::None;
        }
        if self.knobs.faults && self.rng.chance(1, 4) {
            let at = self.rng.below(n_ops);
            return Plan::Fault {
                at,
                plan: FaultPlan::random(&mut self.rng),
            };
        }
        let at = self.rng.below(n_ops);
        match self.rng.below(6) {
            0 => Plan::None,
            1 => Plan::Cut {
                at,
                n: self.rng.below(400),
            },
            2 => Plan::AimWrite { at },
            3 => Plan::AimFlush { at },
            4 => Plan::AimCompact { at },
            _ => Plan::SyncFail { at },
        }
    }

    /// The ops to run at index `i`: the plan's injection if it is due,
    /// otherwise one random op.
    fn ops_at(&mut self, i: u64, plan: Plan) -> Vec<Op> {
        match plan {
            Plan::Cut { at, n } if at == i => {
                let op = self.random_op();
                vec![Op::Cut(n), op]
            }
            Plan::AimWrite { at } if at == i => {
                let n = self.rng.below(2);
                let sync = self.rng.chance(1, 2);
                let w = self.write_op(sync);
                vec![Op::Cut(n), w]
            }
            Plan::AimFlush { at } if at == i => {
                let sync = self.rng.chance(1, 4);
                let w = self.write_op(sync);
                vec![w, Op::Cut(self.rng.below(14)), Op::Flush]
            }
            Plan::AimCompact { at } if at == i => {
                // A put and a flush first, so that L0 holds a table.
                let w = self.write_op(false);
                vec![w, Op::Flush, Op::Cut(self.rng.below(20)), Op::Compact]
            }
            Plan::Fault { at, plan } if at == i => {
                self.note(format!("fault armed: {plan:?}"));
                self.fault_base = self.fs.faults_fired();
                plan.arm(&self.fs, self.seed ^ i);
                self.fault_armed = true;
                self.fault_sync = plan.fails_sync();
                vec![self.random_op()]
            }
            Plan::SyncFail { at } if at == i => {
                self.note("syncs fail from here");
                self.fs.set_fail_syncs(true);
                self.sync_failing = true;
                vec![self.random_op()]
            }
            _ => vec![self.random_op()],
        }
    }

    fn run_ops(&mut self, n_ops: u64, plan: Plan) -> Flow {
        for i in 0..n_ops {
            self.op = i;
            for op in self.ops_at(i, plan) {
                let f = self.step(op);
                if f != Flow::Go {
                    return f;
                }
            }
        }
        if self.sync_failing {
            // No failure surfaced yet: a sync write must fail now.
            self.note("forced sync write");
            let w = self.write_op(true);
            let f = self.step(w);
            assert!(
                f != Flow::Go,
                "{}: a sync write succeeded while every sync fails",
                self.ctx()
            );
            return f;
        }
        Flow::Go
    }

    /// Handles an error from a call of `class`.
    fn failed(&mut self, class: Class, e: &Error) -> Flow {
        if self.fs.is_powered_off() {
            match class {
                Class::Write => self.c.crash_in_write += 1,
                Class::Flush => self.c.crash_in_flush += 1,
                Class::Compact => self.c.crash_in_compact += 1,
                Class::SyncWal | Class::Other => self.c.crash_in_other += 1,
            }
            return Flow::Crashed;
        }
        if (self.sync_failing || self.fault_fired() || self.full_fired()) && class != Class::Other {
            if self.full_fired() && !self.sync_failing && !self.fault_fired() {
                // Slice 032: the full-disk oracle.
                assert!(
                    is_no_space(e) || matches!(e, Error::Poisoned),
                    "{}: {class:?} failed on a full disk with {e:?}; want NoSpace (slice 032)",
                    self.ctx()
                );
                self.c.full_hit += 1;
            }
            return Flow::SyncFailed {
                write: class == Class::Write,
            };
        }
        panic!(
            "{}: {class:?} failed with no fault injected: {e}",
            self.ctx()
        );
    }

    /// A read failed: only acceptable once power is off.
    fn read_failed(&mut self, what: &str, e: &Error) -> Flow {
        if self.fs.is_powered_off() {
            self.c.crash_in_other += 1;
            return Flow::Crashed;
        }
        if self.fault_fired() {
            // Slice 030: a read the fault failed. Reads do not poison; if
            // the fault hit a background read, the next write says so.
            self.note(format!("{what} failed by the fault: {e}"));
            // Spent: a later error is not the fault's.
            self.fault_armed = false;
            return Flow::Go;
        }
        panic!("{}: {what} failed with power on: {e}", self.ctx());
    }

    fn wrote(&mut self, res: gluon_storage::Result<Seq>, n: u32, sync: bool, after: Model) -> Flow {
        match res {
            Ok(seq) => {
                assert!(
                    !(sync && self.sync_failing),
                    "{}: a sync write was acknowledged while every sync fails",
                    self.ctx()
                );
                let first = seq.saturating_sub(u64::from(n) - 1);
                match self.session_seq {
                    Some(prev) => assert_eq!(
                        first,
                        prev + 1,
                        "{}: seqs within one session are contiguous",
                        self.ctx()
                    ),
                    None => assert!(
                        first > self.floor,
                        "{}: first seq {first} after reopen is not above {}, the seq of a recovered write",
                        self.ctx(),
                        self.floor
                    ),
                }
                self.session_seq = Some(seq);
                if self.sync_failing {
                    self.unsynced_since_fail = true;
                }
                self.states.push(after);
                let top = *self.seqs.last().unwrap();
                self.seqs.push(top.max(seq));
                self.acked = self.states.len() - 1;
                if sync {
                    self.lo = self.states.len() - 1;
                }
                Flow::Go
            }
            Err(Error::Poisoned) => {
                // Rejected, so not attempted. Only an earlier failure that
                // went unreported can have poisoned the store.
                if self.fs.is_powered_off() {
                    self.c.crash_in_write += 1;
                    return Flow::Crashed;
                }
                if self.sync_failing || self.fault_fired() || self.full_fired() {
                    return Flow::SyncFailed { write: false };
                }
                panic!(
                    "{}: write returned Poisoned with no fault injected",
                    self.ctx()
                );
            }
            Err(e) => {
                self.states.push(after);
                let top = *self.seqs.last().unwrap();
                self.seqs.push(top);
                self.failed(Class::Write, &e)
            }
        }
    }

    fn step(&mut self, op: Op) -> Flow {
        match op {
            Op::Cut(n) => {
                self.note(format!("cut after {n}"));
                self.fs.cut_power_after(n);
                Flow::Go
            }
            Op::Write { batch, sync, after } => {
                self.note(format!("write {} sync={sync}", batch.len()));
                let r = self.db().write(&batch, sync);
                self.wrote(r, batch.len(), sync, after)
            }
            Op::Put { key, value } => {
                self.note("put");
                let mut after = self.current().clone();
                let r = self.db().put(&key, &value);
                after.insert(key, value);
                let sync = self.opts().sync_writes;
                self.wrote(r, 1, sync, after)
            }
            Op::Delete { key } => {
                self.note("delete");
                let mut after = self.current().clone();
                let r = self.db().delete(&key);
                after.remove(&key);
                let sync = self.opts().sync_writes;
                self.wrote(r, 1, sync, after)
            }
            Op::Flush | Op::SyncWal => {
                let flush = matches!(op, Op::Flush);
                self.note(if flush { "flush" } else { "sync_wal" });
                let r = if flush {
                    self.db().flush()
                } else {
                    self.db().sync_wal()
                };
                match r {
                    Ok(()) => {
                        assert!(
                            !self.unsynced_since_fail,
                            "{}: flush or sync_wal acknowledged unsynced writes while every sync fails",
                            self.ctx()
                        );
                        self.lo = self.states.len() - 1;
                        Flow::Go
                    }
                    Err(e) => self.failed(if flush { Class::Flush } else { Class::SyncWal }, &e),
                }
            }
            Op::Compact => {
                self.note("compact");
                match self.db().compact() {
                    Ok(()) => Flow::Go,
                    Err(e) => self.failed(Class::Compact, &e),
                }
            }
            Op::Check => {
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
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                match self.db().multi_get(&refs) {
                    Ok(got) => {
                        let want: Vec<_> = keys
                            .iter()
                            .map(|k| self.current().get(k).cloned())
                            .collect();
                        assert_eq!(got, want, "{}: multi_get", self.ctx());
                    }
                    Err(e) => return self.read_failed("multi_get", &e),
                }
                Flow::Go
            }
            Op::Scan => {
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
            Op::SnapTake => {
                if self.snaps.len() < MAX_LIVE_SNAPSHOTS {
                    self.note("snapshot");
                    let s = self.db().snapshot();
                    self.snaps.push((s, self.states.len() - 1));
                }
                Flow::Go
            }
            Op::SnapDrop => {
                if !self.snaps.is_empty() {
                    self.note("drop snapshot");
                    let i = self.rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.remove(i);
                }
                Flow::Go
            }
            Op::SnapRead => {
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
        }
    }

    // -- after a sync failure -----------------------------------------------

    /// Criterion 3 inside the harness: later writes are `Poisoned`, reads
    /// keep working, live snapshots still read what they saw.
    fn after_sync_failure(&mut self, failed_write: bool) {
        let ctx = self.ctx();
        let k = rand_key(&mut self.rng, &self.u);
        let mut b = WriteBatch::new();
        b.put(&k, b"after poisoning");
        let db = self.db();
        for sync in [false, true] {
            let r = db.write(&b, sync);
            assert!(
                matches!(r, Err(Error::Poisoned)),
                "{ctx}: write (sync={sync}) after a failed sync: {r:?}"
            );
        }
        let r = db.put(&k, b"x");
        assert!(matches!(r, Err(Error::Poisoned)), "{ctx}: put: {r:?}");
        let r = db.delete(&k);
        assert!(matches!(r, Err(Error::Poisoned)), "{ctx}: delete: {r:?}");

        let got = db
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: reads must keep working after poisoning: {e}"));
        let hi = self.states.len() - 1;
        let candidates: Vec<usize> = if failed_write {
            vec![hi - 1, hi]
        } else {
            vec![hi]
        };
        let Some(&v) = candidates.iter().find(|&&i| pairs(&self.states[i]) == got) else {
            panic!(
                "{ctx}: after poisoning, reads show neither state {candidates:?}: {}",
                diff(&got, &pairs(&self.states[hi]))
            );
        };
        for k in &self.u {
            let g = db
                .get(k)
                .unwrap_or_else(|e| panic!("{ctx}: get after poisoning: {e}"));
            assert_eq!(
                g.as_ref(),
                self.states[v].get(k),
                "{ctx}: get {} after poisoning",
                show(k)
            );
        }
        for (snap, idx) in &self.snaps {
            let got = db
                .scan_at(snap, b"", None, usize::MAX)
                .unwrap_or_else(|e| panic!("{ctx}: scan_at after poisoning: {e}"));
            let want = pairs(&self.states[*idx]);
            if got != want {
                panic!("{ctx}: snapshot after poisoning: {}", diff(&got, &want));
            }
        }
    }

    // -- reopen and verify --------------------------------------------------

    /// Opens the store on `img`, possibly cutting power during the open
    /// (then crashing again and retrying), and verifies the recovered state.
    fn reopen(&mut self, mut img: SimFs, aim: bool) {
        let mut tries = 0;
        let db = loop {
            let aimed = aim && tries < 3 && self.rng.chance(1, 3);
            if aimed {
                let n = self.open_cut(&img, 12);
                self.note(format!("open cut after {n}"));
                img.cut_power_after(n);
            }
            // Slice 030 (`faults` knob): a fault in the open.
            // Slice 032 (ruling 3): `RESERVE` before the open, read before a
            // fault is armed (a read could fire it).
            let reserve_before = reserve_len(&img, Path::new(DIR));
            let rejections_before = current_rename_rejections(&img, Path::new(DIR));
            let faulted = self.knobs.faults && tries < 3 && self.rng.chance(1, 4);
            let base = img.faults_fired();
            let mut plan = None;
            if faulted {
                let p = FaultPlan::random(&mut self.rng);
                self.note(format!("open fault armed: {p:?}"));
                let record = p.arm(&img, self.seed ^ u64::from(self.cycle));
                plan = Some((p, record));
            }
            // Slice 033: paranoid, with no WAL v1 tail tolerance.
            let r = open_on(&img, paranoid(self.opts(), true));
            let fired = faulted && img.faults_fired() > base;
            // Slice 030 (ruling): after a failed sync, only a power loss.
            let sync_fired = fired && plan.as_ref().is_some_and(|(p, _)| p.fails_sync());
            img.clear_faults();
            if img.is_powered_off() {
                // Whatever open returned, it ran into the cut.
                drop(r);
                self.c.crash_in_open += 1;
                let end = if sync_fired {
                    End::PowerLoss
                } else {
                    random_end(&mut self.rng)
                };
                self.note(format!("crash in open, {end:?}"));
                if end != End::Process {
                    self.process_floor = None;
                }
                img = crash_image(&img, end, &mut self.rng);
                // Slice 031 (review L2): the floor also goes if eviction
                // dropped pages of a WAL segment in this process image.
                if !process_floor_holds(&self.knobs, &img, Path::new(DIR)) {
                    self.process_floor = None;
                }
                self.rejudge_rot(&img);
                tries += 1;
                continue;
            }
            match r {
                Ok(db) => {
                    if aimed {
                        img.cut_power_after(u64::MAX);
                    }
                    // Slice 032 (maintainer ruling 4'): an open may
                    // succeed over a fired fault only (a) by releasing
                    // `RESERVE` and rerunning, or (b) without `RESERVE`,
                    // when the fault was out of space on `RESERVE` itself.
                    let report = db.recovery_report();
                    let dir = Path::new(DIR);
                    let mut read_back = false;
                    let tolerance = match &plan {
                        Some((p, record)) if fired => {
                            let on = record.fired_on();
                            let t = reserve_tolerance(p, on.as_deref(), dir, &report);
                            // Slice 031 (the 032 harness low): the CURRENT
                            // read-back after a rename onto CURRENT that ran
                            // out of space consumed the fault.
                            read_back = t.is_none()
                                && read_back_tolerance(
                                    p,
                                    on.as_deref(),
                                    dir,
                                    &report,
                                    current_rename_rejections(&img, dir) - rejections_before,
                                );
                            assert!(
                                t.is_some() || read_back,
                                "{}: open succeeded over an injected fault (swallowed; fired on \
                                 {on:?}, reserve_released {}, reserve_missing {})",
                                self.ctx(),
                                report.reserve_released,
                                report.reserve_missing
                            );
                            t
                        }
                        _ => None,
                    };
                    if read_back {
                        self.note("the CURRENT read-back consumed the fault; RESERVE released");
                        self.c.fault_in_open_read_back += 1;
                    }
                    let size = reserve_size(&self.opts());
                    match tolerance {
                        Some(ReserveTolerance::Released) => {
                            self.note("open ran out of space, released RESERVE and reran");
                            self.c.fault_in_open_reserve_released += 1;
                        }
                        Some(ReserveTolerance::Missing) => {
                            self.note("open could not create RESERVE");
                            self.c.fault_in_open_reserve_missing += 1;
                            reserve_absent_or_partial(&img, dir, size)
                                .unwrap_or_else(|e| panic!("{}: {e}", self.ctx()));
                            self.reserve_due = true;
                        }
                        None if self.reserve_due && !fired && !disk_filled(&img) => {
                            // The next open with free space and no fault.
                            assert!(
                                !report.reserve_missing,
                                "{}: an open with free space reported RESERVE missing",
                                self.ctx()
                            );
                            reserve_full_size(&img, dir, size).unwrap_or_else(|e| {
                                panic!("{}: the open after RESERVE went missing: {e}", self.ctx())
                            });
                            self.c.reserve_recreated += 1;
                            self.reserve_due = false;
                        }
                        None => {}
                    }
                    break db;
                }
                Err(e) if fired => {
                    // Slice 030: the open failed cleanly; retry in the same
                    // boot, or after a crash.
                    self.note(format!("open failed by the fault: {e}"));
                    // Slice 032 (ruling 3): a create_dir before the lock is
                    // not retried and leaves RESERVE alone.
                    if let Some((p, record)) = &plan {
                        let dir = Path::new(DIR);
                        let on = record.fired_on();
                        check_failed_open(
                            p,
                            on.as_deref(),
                            dir,
                            &e,
                            reserve_before,
                            reserve_len(&img, dir),
                        )
                        .unwrap_or_else(|why| panic!("{}: {why}", self.ctx()));
                    }
                    self.c.fault_in_open += 1;
                    if aimed {
                        img.cut_power_after(u64::MAX);
                    }
                    if sync_fired || self.rng.chance(1, 2) {
                        let end = if sync_fired {
                            End::PowerLoss
                        } else {
                            random_end(&mut self.rng)
                        };
                        self.note(format!("crash after the failed open, {end:?}"));
                        if end != End::Process {
                            self.process_floor = None;
                        }
                        img = crash_image(&img, end, &mut self.rng);
                        // Slice 031 (review L2), as above.
                        if !process_floor_holds(&self.knobs, &img, Path::new(DIR)) {
                            self.process_floor = None;
                        }
                        self.rejudge_rot(&img);
                    }
                    tries += 1;
                    continue;
                }
                Err(Error::Corruption(e)) if self.rot.is_some() => {
                    // Slice 030: the rot was detected; the seed ends here.
                    self.note(format!("open refused the rot: {e}"));
                    self.rot_ended = true;
                    return;
                }
                Err(e) if self.knobs.full && disk_filled(&img) => {
                    // Slice 032: on a full disk an open may fail only with
                    // NoSpace; once the filler is removed it must succeed.
                    assert!(
                        is_no_space(&e),
                        "{}: an open on a full disk failed with {e:?}; want NoSpace (slice 032)",
                        self.ctx()
                    );
                    self.note(format!("open found no space ({e}); filler removed"));
                    self.c.full_freed += 1;
                    if aimed {
                        img.cut_power_after(u64::MAX);
                    }
                    free_disk(&img);
                    tries += 1;
                    continue;
                }
                Err(e) => panic!("{}: open failed with no fault injected: {e}", self.ctx()),
            }
        };
        self.fs = img;
        self.full_base = self.fs.full_rejections();
        self.fault_armed = false;
        self.fault_sync = false;
        self.db = Some(db);
        self.sync_failing = false;
        self.unsynced_since_fail = false;
        let Some(k) = self.verify_recovered() else {
            self.rot_ended = true;
            return;
        };
        let base = self.states[k].clone();
        self.floor = self.seqs[k];
        self.states = vec![base];
        self.seqs = vec![self.floor];
        self.lo = 0;
        self.acked = 0;
        self.process_floor = None;
        self.session_seq = None;
    }

    /// The first open of a fresh store, cut at a random op count and then
    /// crashed (a power loss, or a process crash and then a power loss),
    /// possibly more than once. Reading 7: the reopen gives an empty,
    /// writable store.
    fn first_open_with_cuts(&mut self) {
        let mut img = self.fs.clone();
        let mut cuts = 0;
        let db = loop {
            let aimed = cuts == 0 || (cuts < 3 && self.rng.chance(1, 3));
            if aimed {
                let n = self.open_cut(&img, 16);
                self.note(format!("first open cut after {n}"));
                img.cut_power_after(n);
            }
            let r = open_on(&img, self.opts());
            if img.is_powered_off() {
                drop(r);
                self.c.crash_in_first_open += 1;
                let end = if self.rng.chance(1, 2) {
                    End::PowerLoss
                } else {
                    End::ProcessThenPowerLoss
                };
                self.note(format!("crash in first open, {end:?}"));
                img = crash_image(&img, end, &mut self.rng);
                cuts += 1;
                continue;
            }
            match r {
                Ok(db) => {
                    if aimed {
                        img.cut_power_after(u64::MAX);
                    }
                    break db;
                }
                Err(e) => panic!(
                    "{}: open after a cut first open failed (reading 7: the store is new): {e}",
                    self.ctx()
                ),
            }
        };
        self.fs = img;
        self.full_base = self.fs.full_rejections();
        self.db = Some(db);
        let k = self
            .verify_recovered()
            .expect("no rot before the first open");
        assert_eq!(k, 0, "{}: the store must be empty", self.ctx());
        let w = self.write_op(true);
        let f = self.step(w);
        assert!(
            f == Flow::Go,
            "{}: a store reopened after a cut first open is not writable",
            self.ctx()
        );
    }

    /// The recovered store equals `states[k]` for some `lo <= k <= hi`.
    /// Slice 030: `None` if a read refused a rot (`Corruption`), which ends
    /// the seed; after a rot that `rot_loss_allowed`, `k` may be below `lo`.
    fn verify_recovered(&mut self) -> Option<usize> {
        let ctx = self.ctx();
        let db = self.db();
        let got = match db.scan(b"", None, usize::MAX) {
            Ok(got) => got,
            Err(Error::Corruption(_)) if self.rot.is_some() => return None,
            Err(e) => panic!("{ctx}: scan after reopen: {e}"),
        };
        let hi = self.states.len() - 1;
        // Slice 014: after process crashes only, every acknowledged write.
        // This floor holds under `SimFs`'s model, which is milder than Linux
        // in two ways (see the `fs::sim` module docs, "Known limits"): a
        // process crash mid-`write(2)` is all or nothing there, where Linux
        // can leave a short prefix (only of a write not yet acknowledged,
        // which recovery reads as a torn tail); and after a failed sync the
        // bytes it lost stay readable in a Process image, where Linux may
        // evict them. So on Linux, acknowledged unsynced writes made before
        // a failed sync may be missing after a later process crash, which
        // this floor would reject; here they are always kept.
        let lo = match self.process_floor {
            Some(acked) => acked.max(self.lo),
            None => self.lo,
        };
        let lo = if self.rot.as_ref().is_some_and(|r| r.1) {
            self.rot_floor(lo)
        } else {
            lo
        };
        let why = if self.process_floor.is_some() {
            "process crashes only, so every acknowledged write must survive"
        } else {
            "a power loss may drop unsynced writes"
        };
        let Some(k) = (lo..=hi).find(|&k| pairs(&self.states[k]) == got) else {
            panic!(
                "{ctx}: recovered state is not the model after any prefix k in [{lo}, {hi}] \
                 ({why}); against k = {lo}: {}; against k = {hi}: {}",
                diff(&got, &pairs(&self.states[lo])),
                diff(&got, &pairs(&self.states[hi]))
            );
        };
        if self.process_floor.is_some_and(|a| a > self.lo) {
            self.c.process_crash_unsynced_acks += 1;
        }
        let db = self.db();
        let m = &self.states[k];
        let rotted = self.rot.is_some();
        for key in &self.u {
            let g = match db.get(key) {
                Ok(g) => g,
                Err(Error::Corruption(_)) if rotted => return None,
                Err(e) => panic!("{ctx}: get after reopen: {e}"),
            };
            assert_eq!(
                g.as_ref(),
                m.get(key),
                "{ctx}: get {} after reopen (k = {k})",
                show(key)
            );
        }
        let refs: Vec<&[u8]> = self.u.iter().map(Vec::as_slice).collect();
        let want: Vec<_> = self.u.iter().map(|key| m.get(key).cloned()).collect();
        let got = match db.multi_get(&refs) {
            Ok(got) => got,
            Err(Error::Corruption(_)) if rotted => return None,
            Err(e) => panic!("{ctx}: multi_get after reopen: {e}"),
        };
        assert_eq!(got, want, "{ctx}: multi_get after reopen (k = {k})");
        // IL9+IL10 (§I.8 IL10): with ILV on, a recovered store verifies
        // clean.
        // Slice CE: and with `GLUON_CRASH_CODEC` (every packed value
        // decodes).
        if (ilv_knob() || codec_knob::on()) && !rotted {
            let r = db
                .verify()
                .unwrap_or_else(|e| panic!("{ctx}: verify after reopen (k = {k}): {e}"));
            assert!(
                r.is_clean(),
                "{ctx}: the recovered store does not verify clean (k = {k}): {:?}",
                r.problems.iter().take(8).collect::<Vec<_>>()
            );
            codec_knob::note(&r);
        }
        Some(k)
    }

    /// Slice 030 (`rot` knob): flips one synced bit of a store file of
    /// `img` (a table, a manifest, `CURRENT` or a WAL segment; not `lost/`).
    /// Slice 031: judges a rot again on `img`, a crash image made after it
    /// (a crash in an open). The flip may lose sync-acked writes once no
    /// record after the rotted one survives as written: the rotted record
    /// is then the segment's newest, which `rot_loss_allowed` already
    /// allows. Seen with the review's M1 tears: a power loss after the rot
    /// dropped the unsynced record that followed the rotted synced one.
    /// Slice 033 (WAL v2): only a surviving record whose `synced_end`
    /// covers the rotted record (is above its start) proves it synced.
    /// Slice 031 final review: the floor of a recovery after an allowed rot
    /// loss, given the floor `lo` without it. The loss excuses the rotted
    /// record R and what follows it, so the floor drops only to the state
    /// just after the last write before R's batch (every op of which has a
    /// seq below R's first, `rot_seq`). With nothing the rot can drop, the
    /// floor stays `lo`. If R's batch precedes this cycle's base state
    /// (`seqs[0]` is at or above R's seq), the model cannot express the
    /// state before it, and the floor is 0, as before this bound.
    fn rot_floor(&self, lo: usize) -> usize {
        let Some(r_seq) = self.rot_seq else {
            return lo;
        };
        let before = match self.seqs.iter().copied().filter(|&s| s < r_seq).max() {
            Some(prev) => self.seqs.partition_point(|&s| s < prev),
            None => 0,
        };
        lo.min(before)
    }

    fn rejudge_rot(&mut self, img: &SimFs) {
        let (Some((r, allowed)), Some(before)) = (self.rot.as_mut(), self.rot_before.as_ref())
        else {
            return;
        };
        if *allowed {
            return;
        }
        // Slice 031 final review: a segment the open deleted (a cut open at
        // step 9) says nothing about which records survive; leave `allowed`
        // as it is.
        let Ok(now) = gluon_storage::fs::Fs::read_all(img, &r.path) else {
            return;
        };
        let off = r.offset as usize;
        let recs = audit_util::wal_records(before);
        let d = recs
            .iter()
            .find(|&&(a, b)| a <= off && off < b)
            .map_or(off, |&(a, _)| a);
        let survives = recs
            .into_iter()
            .filter(|&(start, _)| start > off)
            .any(|(start, end)| {
                now.get(start..end) == before.get(start..end)
                    && audit_util::wal_synced_end(before, start) > d as u64
            });
        if !survives {
            *allowed = true;
            let note = format!(
                "rot loss now allowed: no record after it survives in {}",
                r.path.display()
            );
            self.note(note);
        }
    }

    fn maybe_rot(&mut self, img: &SimFs) {
        if !self.knobs.rot || !self.rng.chance(1, 4) {
            return;
        }
        let store = |p: &Path| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let top = p.parent() == Some(Path::new(DIR));
            let wal = p.parent() == Some(&*Path::new(DIR).join("wal"));
            (top && (name.ends_with(".gtb") || name.starts_with("MANIFEST-") || name == "CURRENT"))
                || (wal && name.ends_with(".log"))
        };
        // The bytes before the flip, to place it among the WAL records.
        let before: BTreeMap<std::path::PathBuf, Vec<u8>> =
            audit_util::tree(img, &Path::new(DIR).join("wal"));
        if let Some(r) = img.rot(&mut self.rng, store) {
            let allowed = rot_loss_allowed(&r, before.get(&r.path).map(Vec::as_slice));
            self.note(format!("rot {r:?} (loss allowed: {allowed})"));
            self.rot_before = before.get(&r.path).cloned();
            self.rot_seq = self
                .rot_before
                .as_deref()
                .and_then(|seg| first_lost_seq(seg, r.offset as usize));
            self.rot = Some((r, allowed));
            self.c.rot += 1;
        }
    }
}

/// Slice 030: whether a flip at `r` may lose sync-acked writes without an
/// error. Only in a WAL segment (`seg`, its bytes before the flip): in its
/// header, or (slice 033, WAL v2) in a record that no later record's
/// `synced_end` covers (`audit_util::wal_rot_loss_allowed`).
///
/// The header case is a gap no slice-030 fix closes: an invalid header in
/// the newest segment makes it garbage, so its records are dropped silently
/// (`src/wal.rs`: "the newest invalid header is garbage"). Recorded in the
/// slice 030 test report.
/// Slice 031 final review: the seq of the first op of the first record a
/// rot at `off` of the WAL segment `seg` (its bytes before the flip) may
/// drop: the record holding `off`, or the first record for a rot in the
/// segment header; `None` past the records or in a segment without any.
fn first_lost_seq(seg: &[u8], off: usize) -> Option<Seq> {
    let recs = audit_util::wal_records(seg);
    let &(start, _) = if off < audit_util::WAL_HEADER_LEN {
        recs.first()?
    } else {
        recs.iter().find(|&&(a, b)| a <= off && off < b)?
    };
    let at = start + audit_util::WAL_SEQ_AT;
    Some(u64::from_le_bytes(seg[at..at + 8].try_into().unwrap()))
}

fn rot_loss_allowed(r: &Rot, seg: Option<&[u8]>) -> bool {
    let Some(seg) = seg else { return false };
    audit_util::wal_rot_loss_allowed(seg, r.offset as usize)
}

fn crash_cycles(seed: u64) -> Counters {
    let mut r = Run::new(seed);
    // Most seeds cut the first open of the fresh store (reading 7).
    if r.rng.chance(3, 4) {
        r.first_open_with_cuts();
    } else {
        let db = open_on(&r.fs, r.opts()).unwrap_or_else(|e| panic!("first open: {e}"));
        r.db = Some(db);
    }
    let mut crashes = 0;
    // After a Process crash or a same-boot reopen: end the next cycle with a
    // power loss.
    let mut force_power_loss = false;
    let mut same_boot = false;
    while crashes < CRASHES_PER_SEED && r.cycle < MAX_CYCLES {
        r.cycle += 1;
        r.trail.clear();
        r.maybe_fill();
        let n_ops = if force_power_loss && r.rng.chance(1, 2) {
            0
        } else {
            r.rng.below(MAX_OPS_PER_CYCLE)
        };
        let plan = r.pick_plan(n_ops);
        r.note(format!("{n_ops} ops, {plan:?}"));
        let flow = r.run_ops(n_ops, plan);
        if let Flow::SyncFailed { write } = flow {
            r.c.sync_failure += 1;
            if r.fault_fired() {
                r.c.fault_in_run += 1;
            }
            r.after_sync_failure(write);
            // Slice 030 (ruling): no same-boot reopen after a failed sync
            // fault; the power loss below comes first.
            if !r.sync_fault_fired() && r.rng.chance(1, 2) {
                // Same boot, no crash: reopen over the pages a failed sync
                // left readable but not durable (the fsyncgate shape).
                r.note("same-boot reopen");
                r.drop_db();
                r.fs.set_fail_syncs(false);
                r.fs.clear_faults();
                // Slice 031 (`evict`): the kernel may have evicted the
                // pages the failed sync lost.
                let fs = r.fs.clone();
                evict_same_boot(&r.knobs, &fs, &mut r.rng);
                r.reopen(fs, false);
                r.c.sync_failure_same_boot += 1;
                force_power_loss = true;
                same_boot = true;
                continue;
            }
        }
        if flow == Flow::Go {
            r.c.crash_between_ops += 1;
        }
        // Slice 030 (ruling): after a failed sync fault, a power loss; a
        // process crash would keep the page cache, as the same boot does.
        let end = if force_power_loss || r.sync_fault_fired() {
            End::PowerLoss
        } else {
            random_end(&mut r.rng)
        };
        match end {
            End::PowerLoss => r.c.end_power_loss += 1,
            End::Process => r.c.end_process += 1,
            End::ProcessThenPowerLoss => r.c.end_process_then_power_loss += 1,
        }
        if force_power_loss && n_ops == 0 {
            r.c.reopen_then_power_loss += 1;
        }
        if same_boot {
            r.c.same_boot_then_power_loss += 1;
        }
        r.note(format!("{end:?}"));
        let img = crash_image(&r.fs, end, &mut r.rng);
        r.drop_db();
        crashes += 1;
        // Slice 031 (`evict`, review L2): if the process image evicted
        // pages a failed WAL sync lost, only sync-acknowledged writes are
        // owed.
        if end == End::Process && process_floor_holds(&r.knobs, &img, Path::new(DIR)) {
            r.process_floor = Some(r.acked);
        }
        r.fault_armed = false;
        r.fault_sync = false;
        r.maybe_rot(&img);
        r.reopen(img, true);
        if r.rot_ended {
            r.c.rot_refused += 1;
        }
        if r.rot.is_some() {
            // Slice 030: a rot ends the seed once it is verified.
            break;
        }
        force_power_loss = end == End::Process && r.rng.chance(1, 2);
        same_boot = false;
    }
    assert!(
        crashes >= 3 || r.rot.is_some(),
        "only {crashes} crashes in {} cycles",
        r.cycle
    );
    r.drop_db();
    r.c
}

/// Criterion 2 (and 3 and the amendment's same-boot cycle, inside the
/// harness): random ops, random faults, at least 3 crash cycles per seed,
/// and every recovery a valid prefix.
#[test]
fn crash_cycles_recover_a_valid_prefix() {
    let per_seed = for_each_seed("crash_cycles_recover_a_valid_prefix", crash_cycles);
    let mut c = Counters::default();
    for s in &per_seed {
        c.add(s);
    }
    eprintln!(
        "crash_cycles_recover_a_valid_prefix: {} seeds, {c:#?}",
        per_seed.len()
    );
    // Slice 031 (review L5): what the new knobs changed.
    eprintln!("crash: knob firings: {}", audit_util::knob_firings());
    if per_seed.len() < SEEDS_FOR_COUNTERS {
        return;
    }
    let classes = [
        ("crash during a write", c.crash_in_write),
        ("crash during a flush", c.crash_in_flush),
        ("crash during a compaction", c.crash_in_compact),
        ("crash during an open", c.crash_in_open),
        (
            "crash during the first open of a fresh store",
            c.crash_in_first_open,
        ),
        ("crash between ops", c.crash_between_ops),
        ("power loss", c.end_power_loss),
        ("process crash", c.end_process),
        (
            "process crash then power loss",
            c.end_process_then_power_loss,
        ),
        ("sync failure", c.sync_failure),
        ("sync failure, same-boot reopen", c.sync_failure_same_boot),
        (
            "same-boot reopen, then power loss",
            c.same_boot_then_power_loss,
        ),
        ("reopen, no ops, power loss", c.reopen_then_power_loss),
        (
            "process crash after unsynced acknowledged writes (slice 014)",
            c.process_crash_unsynced_acks,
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

// ---------------------------------------------------------------------------
// Criterion 3: sync failure, dedicated

/// Large enough that nothing flushes on its own.
fn roomy(sync_writes: bool) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 8 << 20;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 64 << 20;
        o.level_multiplier = 10;
        o.sync_writes = sync_writes;
        o
    }
}

/// Some random writes; returns the states (`states[0]` empty) and the index
/// of the last acknowledged durable one.
fn prelude(db: &Db, rng: &mut SimRng, u: &[Vec<u8>], states: &mut Vec<Model>, lo: &mut usize) {
    for _ in 0..rng.below(40) {
        let (b, after) = rand_batch(rng, u, states.last().unwrap());
        let sync = rng.chance(1, 3);
        db.write(&b, sync).unwrap();
        states.push(after);
        if sync {
            *lo = states.len() - 1;
        }
    }
}

fn assert_poisoned(db: &Db, ctx: &str) {
    let mut b = WriteBatch::new();
    b.put(b"after", b"poisoned");
    for sync in [false, true] {
        let r = db.write(&b, sync);
        assert!(
            matches!(r, Err(Error::Poisoned)),
            "{ctx}: write sync={sync}: {r:?}"
        );
    }
    assert!(
        matches!(db.put(b"p", b"v"), Err(Error::Poisoned)),
        "{ctx}: put"
    );
    assert!(
        matches!(db.delete(b"p"), Err(Error::Poisoned)),
        "{ctx}: delete"
    );
}

fn assert_state(db: &Db, m: &Model, ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want = pairs(m);
    if got != want {
        panic!("{ctx}: {}", diff(&got, &want));
    }
    for k in universe() {
        let g = db
            .get(&k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(&k)));
        assert_eq!(g.as_ref(), m.get(&k), "{ctx}: get {}", show(&k));
    }
}

/// The recovered state is `states[k]` for some `lo <= k <= hi`; returns k.
fn assert_prefix(db: &Db, states: &[Model], lo: usize, ctx: &str) -> usize {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let hi = states.len() - 1;
    let Some(k) = (lo..=hi).find(|&k| pairs(&states[k]) == got) else {
        panic!(
            "{ctx}: recovered state is no prefix in [{lo}, {hi}]: against lo: {}; against hi: {}",
            diff(&got, &pairs(&states[lo])),
            diff(&got, &pairs(&states[hi]))
        );
    };
    assert_state(db, &states[k], ctx);
    k
}

/// Criterion 3: after `set_fail_syncs(true)` the failing write returns
/// `Err`, later writes return `Poisoned`, reads keep working (and do not
/// show the failed write, which was never published), and every crash image
/// recovers a valid prefix and is writable again.
#[test]
fn failed_wal_sync_poisons_and_crash_images_recover_a_prefix() {
    for_each_seed(
        "failed_wal_sync_poisons_and_crash_images_recover_a_prefix",
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x5F41_1ED0);
            let u = universe();
            let fs = SimFs::new();
            let db = open_on(&fs, roomy(false)).unwrap();
            let mut states = vec![Model::new()];
            let mut lo = 0;
            prelude(&db, &mut rng, &u, &mut states, &mut lo);
            let before = states.last().unwrap().clone();

            fs.set_fail_syncs(true);
            let (b, after) = rand_batch(&mut rng, &u, &before);
            let r = db.write(&b, true);
            assert!(r.is_err(), "a sync write succeeded while syncs fail: {r:?}");
            states.push(after);
            assert_poisoned(&db, "after the failed sync");
            assert_state(&db, &before, "reads after the failed sync");
            assert!(db.sync_wal().is_err(), "sync_wal on a poisoned store");

            for end in [End::Process, End::PowerLoss, End::ProcessThenPowerLoss] {
                let ctx = format!("{end:?}");
                let img = crash_image(&fs, end, &mut rng);
                let db2 =
                    open_on(&img, roomy(false)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
                let k = assert_prefix(&db2, &states, lo, &ctx);
                let mut m = states[k].clone();
                db2.put(b"after-reopen", b"ok")
                    .unwrap_or_else(|e| panic!("{ctx}: a reopened store is not poisoned: {e}"));
                m.insert(b"after-reopen".to_vec(), b"ok".to_vec());
                db2.sync_wal().unwrap();
                assert_state(&db2, &m, &ctx);
            }
            drop(db);
        },
    );
}

/// A sync failure inside `flush()`: the flush fails, later writes are
/// `Poisoned`, reads (and a snapshot taken before) still see everything,
/// including the sealed memtable, and the crash images recover a prefix.
#[test]
fn failed_flush_poisons_and_reads_keep_working() {
    for_each_seed("failed_flush_poisons_and_reads_keep_working", |seed| {
        let mut rng = SimRng::new(seed ^ 0xF1_A5);
        let u = universe();
        let fs = SimFs::new();
        let db = open_on(&fs, roomy(false)).unwrap();
        let mut states = vec![Model::new()];
        let mut lo = 0;
        prelude(&db, &mut rng, &u, &mut states, &mut lo);
        if rng.chance(1, 2) {
            db.flush().unwrap();
            lo = states.len() - 1;
            prelude(&db, &mut rng, &u, &mut states, &mut lo);
        }
        let (b, after) = rand_batch(&mut rng, &u, states.last().unwrap());
        db.write(&b, false).unwrap();
        states.push(after);
        let snap = db.snapshot();
        let now = states.last().unwrap().clone();

        fs.set_fail_syncs(true);
        assert!(db.flush().is_err(), "flush succeeded while syncs fail");
        assert_poisoned(&db, "after the failed flush");
        assert_state(&db, &now, "reads after the failed flush");
        let got = db.scan_at(&snap, b"", None, usize::MAX).unwrap();
        assert!(
            got == pairs(&now),
            "snapshot after the failed flush: {}",
            diff(&got, &pairs(&now))
        );
        drop(snap);

        for end in [End::Process, End::PowerLoss] {
            let ctx = format!("{end:?}");
            let img = crash_image(&fs, end, &mut rng);
            let db2 = open_on(&img, roomy(false)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            assert_prefix(&db2, &states, lo, &ctx);
        }
        drop(db);
    });
}

/// The amendment's fsyncgate cycle: a sync fails, the store is reopened in
/// the same boot with no crash (or after a process crash), and then power
/// is lost. What the reopen recovered, and everything acknowledged after
/// it, must survive the power loss exactly.
#[test]
fn failed_sync_then_same_boot_reopen_then_power_loss() {
    for_each_seed(
        "failed_sync_then_same_boot_reopen_then_power_loss",
        |seed| {
            let mut rng = SimRng::new(seed ^ 0xF5_9A7E);
            let u = universe();
            let via_process = seed % 2 == 1;
            let opts = || {
                let mut o = options(seed);
                o.sync_writes = true;
                o
            };
            let fs = SimFs::new();
            let db = open_on(&fs, opts()).unwrap();
            let mut states = vec![Model::new()];
            let mut lo = 0;
            prelude(&db, &mut rng, &u, &mut states, &mut lo);
            // Unsynced writes: their pages are what the failed sync loses.
            for _ in 0..1 + rng.below(10) {
                let (b, after) = rand_batch(&mut rng, &u, states.last().unwrap());
                db.write(&b, false).unwrap();
                states.push(after);
            }
            fs.set_fail_syncs(true);
            let (b, after) = rand_batch(&mut rng, &u, states.last().unwrap());
            assert!(
                db.write(&b, true).is_err(),
                "a sync write succeeded while syncs fail"
            );
            states.push(after);
            assert_poisoned(&db, "after the failed sync");
            drop(db);

            let boot = if via_process {
                fs.crash(CrashKind::Process, &mut rng)
            } else {
                fs.set_fail_syncs(false);
                fs
            };
            let ctx = if via_process {
                "process crash, reopen"
            } else {
                "same-boot reopen"
            };
            let db = open_on(&boot, opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            let k = assert_prefix(&db, &states, lo, ctx);
            let mut m = states[k].clone();
            // Acknowledged writes after the reopen (sync_writes is on).
            for i in 0..rng.below(5) {
                let key = format!("post{i}").into_bytes();
                db.put(&key, b"acked").unwrap();
                m.insert(key, b"acked".to_vec());
            }
            if rng.chance(1, 3) {
                db.flush().unwrap();
            }

            let img = boot.crash(CrashKind::PowerLoss, &mut rng);
            drop(db);
            let db =
                open_on(&img, opts()).unwrap_or_else(|e| panic!("{ctx}, power loss: open: {e}"));
            assert_state(
                &db,
                &m,
                &format!("{ctx}, then power loss: the reopen's state must survive"),
            );

            // And once more: the second recovery is durable too.
            let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
            drop(db);
            let db =
                open_on(&img2, opts()).unwrap_or_else(|e| panic!("{ctx}, second power loss: {e}"));
            assert_state(&db, &m, &format!("{ctx}, second power loss"));
        },
    );
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `crash`: range ops (bounded and unbounded) in the random mix; `get`, scans both ways and `get_at` on live snapshots.
#[test]
fn range_deletes_in_the_random_mix() {
    rdel_e2e_util::crash_cases::random_mix();
}
