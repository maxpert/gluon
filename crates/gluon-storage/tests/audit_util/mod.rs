//! Shared helpers for slice 030 (`the design notes`):
//! the durability audit's red tests (`tests/durability_audit_*.rs`) and the
//! opt-in fault knobs of the randomized crash harnesses.
//!
//! # Knobs (`GLUON_AUDIT_KNOBS`)
//!
//! Off by default, so that every harness runs exactly as before slice 030.
//! `GLUON_AUDIT_KNOBS=all`, or a comma-separated subset of:
//!
//! - `tears`: every `SimFs` a harness creates gets zero extension on power
//!   loss (G5), partial process writes (G6) and counted `create_dir_all`
//!   (G9);
//! - `open-cut`: a cut aimed at an open is drawn from the whole open, as
//!   measured on a fork of the image (G1), not from its first few ops;
//! - `faults`: a cycle may arm one `SimFs::fail_next` fault (EIO or ENOSPC,
//!   short writes on) on a random op kind and file class (G2, G10). Once a
//!   fault on a sync (a writer's `sync`, `sync_file` or `sync_dir`) fires,
//!   the harness never retries in the same boot, nor after a process crash
//!   (the page cache survives one): it takes a power loss first
//!   ([`power_loss`]) and checks the store against what was durable. A
//!   failed sync may drop pending state that a later, successful sync does
//!   not write back (Linux errseq; `SimFs` drops a directory's pending
//!   entries), which no engine can detect, so a store that went on in that
//!   boot could ack writes that a power loss then loses. This is how
//!   PostgreSQL treats a failed fsync: crash, then recover from what is
//!   durable (maintainer ruling, slice 030). A fault on any other op may
//!   still be retried in the same boot;
//! - `rot`: a crash may flip one synced bit of a random store file (G8),
//!   and the recovery check then accepts `Corruption`.
//!
//! Slice 032 adds `full`, which `all` does not include (ask for it as
//! `all,full`): on some seeds a cycle fills the disk ([`fill_disk`]: a
//! durable filler file outside the store, and `SimFs::set_capacity` just
//! above what is held), so a write, flush, compaction or open may run out of
//! space. The full-disk oracle (slice 032, acceptance 2): a call that fails
//! on the full disk, with no other fault, fails with `NoSpace` (or
//! `Poisoned` after one did); an acknowledged write is never lost; and an
//! open after the filler is removed ([`free_disk`]: the filler goes and the
//! capacity is lifted) always succeeds.
//!
//! The draws a knob needs come from the harness's own `SimRng` only when
//! the knob is on, so a seed replays the same way with the same knobs.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::Options;
use gluon_storage::db::RecoveryReport;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};

// ---------------------------------------------------------------------------
// Knobs

/// The opt-in knobs of the randomized harnesses (see the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Knobs {
    pub tears: bool,
    pub open_cut: bool,
    pub faults: bool,
    pub rot: bool,
    /// Slice 032: fill the disk on some seeds (not part of `all`).
    pub full: bool,
}

impl Knobs {
    /// From `GLUON_AUDIT_KNOBS`; all off when unset.
    pub fn from_env() -> Knobs {
        let Ok(v) = env::var("GLUON_AUDIT_KNOBS") else {
            return Knobs::default();
        };
        let mut k = Knobs::default();
        for w in v.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match w {
                "all" => {
                    k = Knobs {
                        tears: true,
                        open_cut: true,
                        faults: true,
                        rot: true,
                        full: k.full,
                    }
                }
                "tears" => k.tears = true,
                "open-cut" => k.open_cut = true,
                "faults" => k.faults = true,
                "rot" => k.rot = true,
                "full" => k.full = true,
                "none" => {}
                other => panic!(
                    "GLUON_AUDIT_KNOBS: unknown knob {other:?} \
                     (all, tears, open-cut, faults, rot, full, none)"
                ),
            }
        }
        k
    }

    pub fn any(&self) -> bool {
        self.tears || self.open_cut || self.faults || self.rot || self.full
    }

    /// A new `SimFs` with the model knobs this run asks for.
    pub fn sim(&self) -> SimFs {
        let fs = SimFs::new();
        self.apply(&fs);
        fs
    }

    /// Sets the model knobs on `fs` (they carry over to its crash images).
    pub fn apply(&self, fs: &SimFs) {
        if self.tears {
            fs.set_zero_extend(true);
            fs.set_partial_process_writes(true);
            fs.set_count_create_dir(true);
        }
    }
}

/// How many mutating ops an open of `fs` takes, measured on a fork (G1):
/// `fs` itself is untouched. `open` opens a store on the file system it is
/// given and returns whether it succeeded.
pub fn open_ops(fs: &SimFs, open: impl FnOnce(&SimFs) -> bool) -> u64 {
    let probe = fs.fork();
    let before = probe.mutating_ops();
    let _ok = open(&probe);
    probe.mutating_ops() - before
}

// ---------------------------------------------------------------------------
// Faults

/// The class of file a random fault targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Any,
    Table,
    Manifest,
    Current,
    Wal,
    Dir,
}

impl Target {
    pub fn accepts(self, p: &Path) -> bool {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        match self {
            Target::Any => true,
            Target::Table => is_table(p),
            Target::Manifest => name.starts_with("MANIFEST-"),
            Target::Current => name.starts_with("CURRENT"),
            Target::Wal => p.parent().is_some_and(|d| d.ends_with("wal")),
            Target::Dir => p.extension().is_none() && !name.starts_with("MANIFEST-"),
        }
    }
}

/// One fault to arm with `SimFs::fail_next`.
#[derive(Debug, Clone, Copy)]
pub struct FaultPlan {
    pub op: SimOp,
    pub target: Target,
    pub kind: io::ErrorKind,
    /// Skip this many matching ops before the fault fires.
    pub skip: u64,
}

impl FaultPlan {
    /// A random plan: every op kind, every file class, EIO or ENOSPC.
    pub fn random(rng: &mut SimRng) -> FaultPlan {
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
        const TARGETS: [Target; 6] = [
            Target::Any,
            Target::Table,
            Target::Manifest,
            Target::Current,
            Target::Wal,
            Target::Dir,
        ];
        let op = OPS[rng.below(OPS.len() as u64) as usize];
        let target = TARGETS[rng.below(TARGETS.len() as u64) as usize];
        let kind = if rng.chance(1, 2) {
            io::ErrorKind::Other
        } else {
            io::ErrorKind::StorageFull
        };
        FaultPlan {
            op,
            target,
            kind,
            skip: rng.below(4),
        }
    }

    /// Whether the plan fails a sync: a writer's `sync`, `sync_file` or
    /// `sync_dir`. Once such a fault fires, the harness must take a power
    /// loss ([`power_loss`]) before the store opens again (module docs).
    pub fn fails_sync(&self) -> bool {
        matches!(self.op, SimOp::Sync | SimOp::SyncFile | SimOp::SyncDir)
    }

    /// Arms the plan on `fs` (short writes on, seeded from `seed`). The
    /// first `skip` matching ops pass. The returned record holds the path
    /// the fault fired on, once it has.
    pub fn arm(&self, fs: &SimFs, seed: u64) -> FaultRecord {
        fs.set_short_writes(Some(seed));
        let target = self.target;
        let skip = Mutex::new(self.skip);
        let record = FaultRecord::default();
        let fired_on = Arc::clone(&record.0);
        fs.fail_next(
            self.op,
            move |p| {
                if !target.accepts(p) {
                    return false;
                }
                let mut left = skip.lock().unwrap_or_else(|e| e.into_inner());
                if *left == 0 {
                    // `SimFs` fires an armed fault exactly when its
                    // predicate accepts a path of a matching op, and never
                    // asks again once its count (1) is spent: this is the
                    // path it fires on.
                    let mut f = fired_on.lock().unwrap_or_else(|e| e.into_inner());
                    *f = Some(p.to_path_buf());
                    return true;
                }
                *left -= 1;
                false
            },
            self.kind,
            1,
        );
        record
    }
}

/// Slice 032: the path an armed [`FaultPlan`] fired on (`None` until it
/// fires). Recorded by the harness's own predicate, not inferred from the
/// plan's [`Target`] class.
#[derive(Debug, Clone, Default)]
pub struct FaultRecord(Arc<Mutex<Option<PathBuf>>>);

impl FaultRecord {
    pub fn fired_on(&self) -> Option<PathBuf> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Slice 032 (maintainer ruling 4', review round 1 findings 4 and 5): why
/// an open may return `Ok` over a fault that fired in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveTolerance {
    /// (a) The open ran out of space, released `RESERVE` and reran.
    Released,
    /// (b) The fault was out of space on `RESERVE` itself (or on the file
    /// the open grows it through, see [`is_reserve_file`]), in the open's
    /// last step (creating it), which succeeds without it.
    Missing,
}

/// The file an open grows `RESERVE` through (slice 032, review round 1,
/// maintainer ruling 1): written at full size, synced, renamed over
/// `RESERVE`, then the directory synced.
pub const RESERVE_TMP: &str = "RESERVE.tmp";

/// Slice 032: whether `p` is the store's reserve file, `dir/RESERVE`, or
/// the file an open grows it through, `dir/RESERVE.tmp` (review round 1,
/// maintainer ruling 1).
pub fn is_reserve_file(dir: &Path, p: &Path) -> bool {
    p == dir.join(RESERVE) || p == dir.join(RESERVE_TMP)
}

/// Slice 032 (review round 1, maintainer ruling 3): whether a fault that
/// fired on `fired_on` hit step 1 of a read-write open, its `create_dir`
/// of the store directories, before the store lock: a `CreateDir` on `dir`,
/// `dir/wal` or an ancestor of `dir`. The open's only other directory
/// creation is `lost/`'s, after the lock.
pub fn create_dir_before_lock(plan: &FaultPlan, fired_on: Option<&Path>, dir: &Path) -> bool {
    plan.op == SimOp::CreateDir
        && fired_on.is_some_and(|p| p == dir.join("wal") || dir.starts_with(p))
}

/// Slice 032 (review round 1, maintainer ruling 3): the check on a
/// read-write open that failed with `err` over the fired fault `plan`. A
/// `create_dir` that fails before the lock ([`create_dir_before_lock`]) is
/// not retried: out of space, the open fails with `NoSpace`, and `RESERVE`
/// is untouched (`reserve_before` and `reserve_after`, its length before
/// and after the open, are equal). Any other fault: `Ok`.
pub fn check_failed_open(
    plan: &FaultPlan,
    fired_on: Option<&Path>,
    dir: &Path,
    err: &gluon_storage::Error,
    reserve_before: Option<u64>,
    reserve_after: Option<u64>,
) -> Result<(), String> {
    if !create_dir_before_lock(plan, fired_on, dir) {
        return Ok(());
    }
    if plan.kind == io::ErrorKind::StorageFull && !is_no_space(err) {
        return Err(format!(
            "a StorageFull create_dir before the lock (on {fired_on:?}) failed the open with \
             {err:?}; want NoSpace"
        ));
    }
    if reserve_before != reserve_after {
        return Err(format!(
            "a create_dir that failed before the lock (on {fired_on:?}) changed RESERVE: \
             {reserve_before:?} -> {reserve_after:?} B"
        ));
    }
    Ok(())
}

/// Slice 032 (maintainer ruling 4', review round 1 findings 4 and 5):
/// whether an open of the store at `dir` that returned `Ok` with `report`
/// may have done so over the fired fault `plan` (`fired_on`: the path it
/// fired on). `None`: the fault was swallowed. Both cases need
/// `StorageFull`:
///
/// - (a) on `Append`, `Flush`, `Create`, `Rename` or `CreateDir` (finding
///   4: a rename or a directory creation that fails with `StorageFull` ran
///   out of space too), with `reserve_released`; but never a `CreateDir`
///   before the lock ([`create_dir_before_lock`], ruling 3), which is not
///   retried;
/// - (b) on `Append`, `Flush`, `Create` or `Sync` (finding 5: an fsync of
///   a new or grown reserve that reports `StorageFull` leaves it missing),
///   or `Rename` (review round 2, L1: the rename of `RESERVE.tmp` over a
///   shorter `RESERVE` that fails with `StorageFull` leaves the old one),
///   fired on a reserve file ([`is_reserve_file`]), with `reserve_missing`
///   and not `reserve_released`.
pub fn reserve_tolerance(
    plan: &FaultPlan,
    fired_on: Option<&Path>,
    dir: &Path,
    report: &RecoveryReport,
) -> Option<ReserveTolerance> {
    if plan.kind != io::ErrorKind::StorageFull {
        return None;
    }
    let releases = matches!(
        plan.op,
        SimOp::Append | SimOp::Flush | SimOp::Create | SimOp::Rename | SimOp::CreateDir
    ) && !create_dir_before_lock(plan, fired_on, dir);
    if releases && report.reserve_released {
        return Some(ReserveTolerance::Released);
    }
    // Review round 2, L1: a `Rename` only on a reserve file, as every
    // fault of (b) (the check below).
    let misses = matches!(
        plan.op,
        SimOp::Append | SimOp::Flush | SimOp::Create | SimOp::Sync | SimOp::Rename
    );
    if misses
        && report.reserve_missing
        && !report.reserve_released
        && fired_on.is_some_and(|p| is_reserve_file(dir, p))
    {
        return Some(ReserveTolerance::Missing);
    }
    None
}

/// The image a power loss leaves of `fs`: what the harness must reopen
/// after a sync fault fired (module docs), instead of `fs` itself or a
/// process crash image of it.
pub fn power_loss(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    fs.crash(CrashKind::PowerLoss, rng)
}

// ---------------------------------------------------------------------------
// A full disk (slice 032)

/// The filler file: outside every store directory the harnesses use.
pub const FILLER: &str = "/filler";

/// Chunk of the filler's writes.
const FILLER_CHUNK: usize = 1 << 20;

fn write_filler(fs: &SimFs, len: u64) -> io::Result<()> {
    let root = Path::new("/");
    fs.create_dir_all(root)?;
    let path = Path::new(FILLER);
    if fs.exists(path) {
        fs.remove(path)?;
    }
    let mut f = fs.create(path)?;
    let zeros = vec![0u8; FILLER_CHUNK];
    let mut left = len;
    while left > 0 {
        let n = left.min(FILLER_CHUNK as u64) as usize;
        f.append(&zeros[..n])?;
        left -= n as u64;
    }
    f.sync()?;
    drop(f);
    fs.sync_dir(root)
}

/// Runs the harness's own file work `f` on `fs` out of reach of a cut
/// scheduled there (`SimFs::take_cut`), which is scheduled again after it
/// with the ops it had left.
fn uncut<T>(fs: &SimFs, f: impl FnOnce() -> T) -> T {
    let cut = fs.take_cut();
    let t = f();
    if let Some(n) = cut {
        fs.cut_power_after(n);
    }
    t
}

/// Fills `fs` so that exactly `free` bytes stay free: writes a durable
/// filler of `len` bytes ([`FILLER`], replacing an older one), then sets
/// the capacity to what is held plus `free`. The capacity carries over to
/// crash images, and the filler survives them. Its ops are mutating ops of
/// `fs`, but a scheduled cut does not strike them (it keeps its count).
pub fn fill_disk(fs: &SimFs, len: u64, free: u64) {
    uncut(fs, || {
        fs.set_capacity(None);
        write_filler(fs, len).unwrap_or_else(|e| panic!("writing the filler: {e}"));
        fs.set_capacity(Some(fs.used_bytes() + free));
    });
}

/// The filler's length, if there is one.
pub fn filler_len(fs: &SimFs) -> Option<u64> {
    fs.read_all(Path::new(FILLER)).ok().map(|b| b.len() as u64)
}

/// Frees `by` bytes by rewriting the filler `by` bytes shorter (removed if
/// that is all of it), durably; the capacity stays.
pub fn shrink_filler(fs: &SimFs, by: u64) {
    let len = filler_len(fs).expect("no filler to shrink");
    let cap = fs.capacity();
    uncut(fs, || {
        fs.set_capacity(None);
        let r = if by >= len {
            fs.remove(Path::new(FILLER))
                .and_then(|()| fs.sync_dir(Path::new("/")))
        } else {
            write_filler(fs, len - by)
        };
        fs.set_capacity(cap);
        r.unwrap_or_else(|e| panic!("shrinking the filler: {e}"));
    });
}

/// Frees the disk: removes the filler (durably) and lifts the capacity.
pub fn free_disk(fs: &SimFs) {
    uncut(fs, || {
        fs.set_capacity(None);
        if fs.exists(Path::new(FILLER)) {
            fs.remove(Path::new(FILLER))
                .and_then(|()| fs.sync_dir(Path::new("/")))
                .unwrap_or_else(|e| panic!("removing the filler: {e}"));
        }
    });
}

/// The store's reserve file, `dir/RESERVE` (slice 032).
pub const RESERVE: &str = "RESERVE";

/// The size of `RESERVE` an open with `o` keeps (slice 032, the
/// `Options::reserve_bytes` docs): `reserve_bytes`, or by default
/// `2 × wal_segment_bytes + 2 × memtable_bytes`.
pub fn reserve_size(o: &Options) -> u64 {
    o.reserve_bytes.unwrap_or_else(|| {
        let mem = u64::try_from(o.memtable_bytes).unwrap_or(u64::MAX);
        o.wal_segment_bytes
            .saturating_mul(2)
            .saturating_add(mem.saturating_mul(2))
    })
}

/// The length of `dir/RESERVE` on `fs`, or `None` if there is none.
pub fn reserve_len(fs: &SimFs, dir: &Path) -> Option<u64> {
    fs.read_all(&dir.join(RESERVE)).ok().map(|b| b.len() as u64)
}

/// `Err` unless `dir/RESERVE` is absent or shorter than `size` (ruling 4'
/// (b): after an open that could not create it).
pub fn reserve_absent_or_partial(fs: &SimFs, dir: &Path, size: u64) -> Result<(), String> {
    match reserve_len(fs, dir) {
        Some(len) if len >= size => Err(format!(
            "RESERVE is {len} bytes after an open that reported it missing (full size {size})"
        )),
        _ => Ok(()),
    }
}

/// `Err` unless `dir/RESERVE` is exactly `size` bytes.
pub fn reserve_full_size(fs: &SimFs, dir: &Path, size: u64) -> Result<(), String> {
    match reserve_len(fs, dir) {
        Some(len) if len == size => Ok(()),
        got => Err(format!("RESERVE is {got:?} bytes, want {size}")),
    }
}

/// Whether `fs` has a full disk set up: a capacity and a filler.
pub fn disk_filled(fs: &SimFs) -> bool {
    fs.capacity().is_some() && fs.exists(Path::new(FILLER))
}

/// Whether `e` is the engine's full-disk error with an `io::Error` of kind
/// `StorageFull` inside.
pub fn is_no_space(e: &gluon_storage::Error) -> bool {
    matches!(e, gluon_storage::Error::NoSpace(io) if io.kind() == io::ErrorKind::StorageFull)
}

// ---------------------------------------------------------------------------
// Files

pub fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

/// Every file under `root` (recursively) with its bytes.
pub fn tree(fs: &dyn Fs, root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(names) = fs.list(&d) else { continue };
        for n in names {
            let p = d.join(&n);
            match fs.read_all(&p) {
                Ok(b) => {
                    out.insert(p, b);
                }
                Err(_) => stack.push(p),
            }
        }
    }
    out
}

/// The names in `dir` (empty if it is missing).
pub fn names(fs: &dyn Fs, dir: &Path) -> Vec<String> {
    fs.list(dir).unwrap_or_default()
}

/// Describes how two trees differ, or `None` if equal.
pub fn tree_diff(
    before: &BTreeMap<PathBuf, Vec<u8>>,
    after: &BTreeMap<PathBuf, Vec<u8>>,
) -> Option<String> {
    let mut d = Vec::new();
    for (p, b) in before {
        match after.get(p) {
            None => d.push(format!("{} removed", p.display())),
            Some(a) if a != b => d.push(format!(
                "{} changed ({} B -> {} B)",
                p.display(),
                b.len(),
                a.len()
            )),
            _ => {}
        }
    }
    for p in after.keys() {
        if !before.contains_key(p) {
            d.push(format!("{} added", p.display()));
        }
    }
    (!d.is_empty()).then(|| d.join(", "))
}

// ---------------------------------------------------------------------------
// WAL layout (m0-plan §P1; `src/wal.rs` module docs)

pub const WAL_HEADER_LEN: usize = 64;
pub const WAL_RECORD_HEADER_LEN: usize = 24;
pub const WAL_LINK_LEN: usize = 8;

/// The byte ranges of the records of a segment, parsed by their length
/// fields only (no checksum is checked), up to the first record that does
/// not fit.
pub fn wal_records(seg: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = WAL_HEADER_LEN;
    while at + WAL_RECORD_HEADER_LEN <= seg.len() {
        let body = u32::from_le_bytes(seg[at..at + 4].try_into().unwrap()) as usize;
        let end = at + WAL_RECORD_HEADER_LEN + body + WAL_LINK_LEN;
        if body == 0 || end > seg.len() {
            break;
        }
        out.push((at, end));
        at = end;
    }
    out
}

// ---------------------------------------------------------------------------
// Tables

/// Table footer length and the offset of its file number (`src/table.rs`
/// module docs: `0x30 u64 file number`, `0x38 u64 checksum`).
pub const TABLE_FOOTER_LEN: usize = 64;

/// A table's bytes without the footer's file number and checksum: two
/// tables built from the same entries under different numbers are equal
/// here (F6).
pub fn table_content(b: &[u8]) -> Vec<u8> {
    if b.len() < TABLE_FOOTER_LEN {
        return b.to_vec();
    }
    let f = b.len() - TABLE_FOOTER_LEN;
    let mut v = b[..f + 0x30].to_vec();
    v.extend_from_slice(&[0u8; 16]);
    v
}

// ---------------------------------------------------------------------------
// Seeds

/// `GLUON_AUDIT_SEED` (replay one) or `GLUON_AUDIT_SEEDS` (how many,
/// default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_AUDIT_SEED") {
        return vec![s.trim().parse().expect("GLUON_AUDIT_SEED must be a u64")];
    }
    let n = env::var("GLUON_AUDIT_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_AUDIT_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}
