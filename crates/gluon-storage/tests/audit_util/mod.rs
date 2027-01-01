//! Shared helpers for the durability tests (`tests/durability_audit_*.rs`) and the opt-in fault
//! knobs of the randomized crash harnesses.
//!
//! # Knobs (`GLUON_AUDIT_KNOBS`)
//!
//! Off by default. `GLUON_AUDIT_KNOBS=all`, or a comma-separated subset of:
//!
//! - `tears`: every `SimFs` a harness creates gets zero extension on power loss, partial process
//!   writes and counted `create_dir_all`;
//! - `open-cut`: a cut aimed at an open is drawn from the whole open, as measured on a fork of the
//!   image, not from its first few ops;
//! - `faults`: a cycle may arm one `SimFs::fail_next` fault (EIO or ENOSPC, short writes on) on a
//!   random op kind and file class. Once a fault on a sync (a writer's `sync`, `sync_file` or
//!   `sync_dir`) fires, the harness never retries in the same boot, nor after a process crash (the
//!   page cache survives one): it takes a power loss first ([`power_loss`]) and checks the store
//!   against what was durable. A failed sync may drop pending state that a later, successful sync
//!   does not write back (Linux errseq; `SimFs` drops a directory's pending entries), which no
//!   engine can detect, so a store that went on in that boot could ack writes that a power loss
//!   then loses. This is how PostgreSQL treats a failed fsync: crash, then recover from what is
//!   durable. A fault on any other op may still be retried in the same boot;
//! - `rot`: a crash may flip one synced bit of a random store file, and the recovery check then
//!   accepts `Corruption`.
//!
//! `full` is not part of `all` (ask for it as `all,full`): on some seeds a cycle fills the disk
//! ([`fill_disk`]: a durable filler file outside the store, and `SimFs::set_capacity` just above
//! what is held), so a write, flush, compaction or open may run out of space. The full-disk oracle:
//! a call that fails on the full disk, with no other fault, fails with `NoSpace` (or `Poisoned`
//! after one did); an acknowledged write is never lost; and an open after the filler is removed
//! ([`free_disk`]: the filler goes and the capacity is lifted) always succeeds.
//!
//! Four more knobs, all part of `all`, each set a `SimFs` mode on every `SimFs` a harness creates
//! ([`Knobs::apply`]), which carries over to its crash images:
//!
//! - `reorder`: at a power loss each pending directory operation survives independently, under name
//!   dependencies, and a file's sync may persist its own create (`SimFs::set_reorder_dir_ops`);
//! - `stale`: a dropped region inside a file's new size reads as a deleted file's bytes or random
//!   bytes, not zeros (`SimFs::set_stale_reads`);
//! - `evict`: a process crash image evicts what a failed sync lost (`SimFs::set_evict`); a harness
//!   that reopens in the same boot after a failed sync calls [`evict_same_boot`] first, and drops
//!   its "every acknowledged write survives a process crash" floor for a process image in which
//!   eviction dropped pages of a WAL segment ([`process_floor_holds`]);
//! - `torn-sector`: a torn sector may keep a prefix of itself, and a torn write may instead keep or
//!   drop whole 4 KiB pages (`SimFs::set_torn_sectors` and `SimFs::set_page_tears`).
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
    /// Fill the disk on some seeds (not part of `all`).
    pub full: bool,
    /// Reordered directory operations.
    pub reorder: bool,
    /// Stale bytes in dropped regions.
    pub stale: bool,
    /// Eviction of what a failed sync lost.
    pub evict: bool,
    /// Torn sectors and atomic pages.
    pub torn_sector: bool,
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
                        reorder: true,
                        stale: true,
                        evict: true,
                        torn_sector: true,
                    }
                }
                "tears" => k.tears = true,
                "open-cut" => k.open_cut = true,
                "faults" => k.faults = true,
                "rot" => k.rot = true,
                "full" => k.full = true,
                "reorder" => k.reorder = true,
                "stale" => k.stale = true,
                "evict" => k.evict = true,
                "torn-sector" => k.torn_sector = true,
                "none" => {}
                other => panic!(
                    "GLUON_AUDIT_KNOBS: unknown knob {other:?} (all, tears, open-cut, faults, \
                     rot, full, reorder, stale, evict, torn-sector, none)"
                ),
            }
        }
        k
    }

    pub fn any(&self) -> bool {
        self.tears
            || self.open_cut
            || self.faults
            || self.rot
            || self.full
            || self.reorder
            || self.stale
            || self.evict
            || self.torn_sector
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
        if self.reorder {
            fs.set_reorder_dir_ops(true);
        }
        if self.stale {
            fs.set_stale_reads(true);
        }
        if self.evict {
            fs.set_evict(true);
        }
        if self.torn_sector {
            fs.set_torn_sectors(true);
            fs.set_page_tears(true);
        }
    }

    /// The knob names this run has on, for a suite's log.
    pub fn names(&self) -> String {
        let all = [
            (self.tears, "tears"),
            (self.open_cut, "open-cut"),
            (self.faults, "faults"),
            (self.rot, "rot"),
            (self.full, "full"),
            (self.reorder, "reorder"),
            (self.stale, "stale"),
            (self.evict, "evict"),
            (self.torn_sector, "torn-sector"),
        ];
        let on: Vec<&str> = all.iter().filter(|(b, _)| *b).map(|(_, n)| *n).collect();
        if on.is_empty() {
            "none".to_owned()
        } else {
            on.join(",")
        }
    }
}

/// With the `evict` knob: before a same-boot reopen after a failed sync, evicts from `fs` what the
/// failed sync lost, as Linux may once writeback failed (`SimFs::evict_lost`), with draws from
/// `rng`. Does nothing (and draws nothing) with the knob off.
pub fn evict_same_boot(knobs: &Knobs, fs: &SimFs, rng: &mut SimRng) {
    if knobs.evict {
        fs.evict_lost(rng);
    }
}

/// With the `evict` knob: whether a harness's "every acknowledged write survives a process crash"
/// floor still holds for the process image `img` of the store in `dir`. It does not only when
/// eviction actually dropped pages of a WAL segment in that image (`SimFs::evicted_paths`), which
/// needs a failed sync of that segment: the failed sync lost the acknowledged unsynced writes
/// before it, and eviction made that visible, as Linux may. Writes acknowledged by a successful
/// sync are still owed.
pub fn process_floor_holds(knobs: &Knobs, img: &SimFs, dir: &Path) -> bool {
    let wal = dir.join("wal");
    !(knobs.evict
        && img.evicted_paths().iter().any(|p| {
            p.parent() == Some(wal.as_path()) && p.extension().is_some_and(|e| e == "log")
        }))
}

/// How many images each model knob changed in this test binary (`SimFs::knob_firings`), as one line
/// to print.
pub fn knob_firings() -> String {
    SimFs::knob_firings()
        .iter()
        .map(|(k, n)| format!("{k} {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// How many mutating ops an open of `fs` takes, measured on a fork: `fs` itself is untouched.
/// `open` opens a store on the file system it is given and returns whether it succeeded.
pub fn open_ops(fs: &SimFs, open: impl FnOnce(&SimFs) -> bool) -> u64 {
    let probe = fs.fork();
    let before = probe.mutating_ops();
    let _ok = open(&probe);
    probe.mutating_ops() - before
}

/// [`Options`] with `paranoid_checks` set to `paranoid`.
pub fn paranoid(mut o: Options, paranoid: bool) -> Options {
    o.paranoid_checks = paranoid;
    o
}

/// A crash of `fs` drawn from `rng`: a power loss, a process crash, or a
/// process crash and then a power loss of its image.
pub fn crash_any(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    match rng.below(3) {
        0 => fs.crash(CrashKind::PowerLoss, rng),
        1 => fs.crash(CrashKind::Process, rng),
        _ => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// With the `open-cut` knob: before a harness opens a store on `*img`, cuts opens of it. Up to 3
/// times (chance 1/3 each) an open (`open`) is cut at a point drawn from the whole open (measured
/// on a fork); if the cut reached it, `*img` becomes a crash image ([`crash_any`]) and the next try
/// runs on that. An open the cut did not reach is closed, its cut disarmed, and the cutting stops.
/// Returns how many cut opens crashed; the harness then opens `*img` its usual way. Draws nothing
/// with the knob off.
pub fn cut_opens<T>(
    knobs: &Knobs,
    img: &mut SimFs,
    rng: &mut SimRng,
    mut open: impl FnMut(&SimFs) -> gluon_storage::Result<T>,
) -> u32 {
    let mut cuts = 0;
    while knobs.open_cut && cuts < 3 && rng.chance(1, 3) {
        let total = open_ops(img, |f| open(f).is_ok());
        img.cut_power_after(rng.below(total + 1));
        let r = open(img);
        let reached = img.is_powered_off();
        drop(r);
        if !reached {
            img.cut_power_after(u64::MAX);
            break;
        }
        *img = crash_any(img, rng);
        cuts += 1;
    }
    cuts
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

/// The path an armed [`FaultPlan`] fired on (`None` until it fires). Recorded by the harness's own
/// predicate, not inferred from the plan's [`Target`] class.
#[derive(Debug, Clone, Default)]
pub struct FaultRecord(Arc<Mutex<Option<PathBuf>>>);

impl FaultRecord {
    pub fn fired_on(&self) -> Option<PathBuf> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Why an open may return `Ok` over a fault that fired in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveTolerance {
    /// (a) The open ran out of space, released `RESERVE` and reran.
    Released,
    /// (b) The fault was out of space on `RESERVE` itself (or on the file
    /// the open grows it through, see [`is_reserve_file`]), in the open's
    /// last step (creating it), which succeeds without it.
    Missing,
}

/// The file an open grows `RESERVE` through: written at full size, synced, renamed over `RESERVE`,
/// then the directory synced.
pub const RESERVE_TMP: &str = "RESERVE.tmp";

/// Whether `p` is the store's reserve file, `dir/RESERVE`, or the file an open grows it through,
/// `dir/RESERVE.tmp`.
pub fn is_reserve_file(dir: &Path, p: &Path) -> bool {
    p == dir.join(RESERVE) || p == dir.join(RESERVE_TMP)
}

/// Whether a fault that fired on `fired_on` hit step 1 of a read-write open, its `create_dir` of
/// the store directories, before the store lock: a `CreateDir` on `dir`, `dir/wal` or an ancestor
/// of `dir`. The open's only other directory creation is `lost/`'s, after the lock.
pub fn create_dir_before_lock(plan: &FaultPlan, fired_on: Option<&Path>, dir: &Path) -> bool {
    plan.op == SimOp::CreateDir
        && fired_on.is_some_and(|p| p == dir.join("wal") || dir.starts_with(p))
}

/// The check on a read-write open that failed with `err` over the fired fault `plan`. A
/// `create_dir` that fails before the lock ([`create_dir_before_lock`]) is not retried: out of
/// space, the open fails with `NoSpace`, and `RESERVE` is untouched (`reserve_before` and
/// `reserve_after`, its length before and after the open, are equal). Any other fault: `Ok`.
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

/// Whether an open of the store at `dir` that returned `Ok` with `report` may have done so over the
/// fired fault `plan` (`fired_on`: the path it fired on). `None`: the fault was swallowed. Both
/// cases need `StorageFull`:
///
/// - (a) on `Append`, `Flush`, `Create`, `Rename` or `CreateDir` (a rename or a directory creation
///   that fails with `StorageFull` ran out of space too), with `reserve_released`; but never a
///   `CreateDir` before the lock ([`create_dir_before_lock`]), which is not retried;
/// - (b) on `Append`, `Flush`, `Create` or `Sync` (an fsync of a new or grown reserve that reports
///   `StorageFull` leaves it missing), or `Rename` (the rename of `RESERVE.tmp` over a shorter
///   `RESERVE` that fails with `StorageFull` leaves the old one), fired on a reserve file
///   ([`is_reserve_file`]), with `reserve_missing` and not `reserve_released`.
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
    // A `Rename` counts here only on a reserve file, as every fault of case (b) (checked below).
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

/// Whether an open that returned `Ok` over the fired fault `plan` did so only through the `CURRENT`
/// read-back (`src/db/open_fs.rs`): a rename onto `dir/CURRENT` failed for lack of space (real
/// capacity: `rename_rejections`, what [`current_rename_rejections`] grew by during the open, is
/// above 0), the read-back of `CURRENT` that follows consumed the armed `Read` fault on `CURRENT`,
/// and the open then released `RESERVE` and reran. Exactly that case, and nothing wider.
pub fn read_back_tolerance(
    plan: &FaultPlan,
    fired_on: Option<&Path>,
    dir: &Path,
    report: &RecoveryReport,
    rename_rejections: u64,
) -> bool {
    plan.op == SimOp::Read
        && fired_on == Some(dir.join(CURRENT).as_path())
        && rename_rejections > 0
        && report.reserve_released
}

/// The store's `CURRENT` file name.
pub const CURRENT: &str = "CURRENT";

/// Renames onto `dir/CURRENT` that the capacity of `fs` failed (see
/// [`read_back_tolerance`]).
pub fn current_rename_rejections(fs: &SimFs, dir: &Path) -> u64 {
    fs.full_rejections_on(SimOp::Rename, &dir.join(CURRENT))
}

/// The image a power loss leaves of `fs`: what the harness must reopen
/// after a sync fault fired (module docs), instead of `fs` itself or a
/// process crash image of it.
pub fn power_loss(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    fs.crash(CrashKind::PowerLoss, rng)
}

// ---------------------------------------------------------------------------
// A full disk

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

/// The store's reserve file, `dir/RESERVE`.
pub const RESERVE: &str = "RESERVE";

/// The size of `RESERVE` an open with `o` keeps (see `Options::reserve_bytes`): `reserve_bytes`, or
/// by default `2 × wal_segment_bytes + 2 × memtable_bytes`.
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

/// `Err` unless `dir/RESERVE` is absent or shorter than `size` (as after an open that could not
/// create it).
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
// WAL layout, version 2

pub const WAL_HEADER_LEN: usize = 64;
/// The v2 record header: `body_len` (u32), version, kind, flags (u16),
/// seq (u64), `synced_end` (u32), `head_check` (u32), checksum (u64).
pub const WAL_RECORD_HEADER_LEN: usize = 32;
pub const WAL_LINK_LEN: usize = 8;
/// Offsets in a v2 record header.
pub const WAL_SEQ_AT: usize = 0x08;
pub const WAL_SYNCED_END_AT: usize = 0x10;
pub const WAL_HEAD_CHECK_AT: usize = 0x14;
pub const WAL_CHECKSUM_AT: usize = 0x18;
/// `SEED_WAL` and the v2 `head_check` seed (`src/coding.rs`).
pub const WAL_SEED: u64 = u64::from_le_bytes(*b"GLN-WAL-");
pub const WAL_HEAD_SEED: u64 = u64::from_le_bytes(*b"GLN-WALH");

/// Offset of the store key in a segment header.
pub const WAL_KEY_AT: usize = 0x30;

fn wal_xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

/// The store key K of the store with this UUID, computed here from the format's definition
/// (FORMAT.md section 4.1) and not by the engine: its first 8 bytes, little-endian. For the tests
/// that must fail when a header holds the wrong key; the helpers below take the key from the
/// segment's own header ([`wal_header_key`]).
pub fn wal_store_key(uuid: &[u8; 16]) -> u64 {
    u64::from_le_bytes(uuid[..8].try_into().unwrap())
}

/// The store key the segment `seg` names in its header: 0 in a raw segment built without a store.
pub fn wal_header_key(seg: &[u8]) -> u64 {
    u64::from_le_bytes(seg[WAL_KEY_AT..WAL_KEY_AT + 8].try_into().unwrap())
}

/// Recomputes every checksum of the segment at `path` under the key its
/// header holds: the header's, and each record's `head_check`, checksum and
/// link.
pub fn wal_reseal(path: &Path, b: &mut [u8]) {
    let n = wal_segment_number(path) ^ wal_header_key(b);
    let mut link = wal_xxh3(&b[..0x38], WAL_SEED);
    b[0x38..0x40].copy_from_slice(&link.to_le_bytes());
    for (at, end) in wal_records(b) {
        let head = wal_xxh3(&b[at..at + WAL_HEAD_CHECK_AT], WAL_HEAD_SEED ^ n) as u32;
        b[at + WAL_HEAD_CHECK_AT..at + WAL_CHECKSUM_AT].copy_from_slice(&head.to_le_bytes());
        let mut covered = b[at..at + WAL_CHECKSUM_AT].to_vec();
        covered.extend_from_slice(&b[at + WAL_RECORD_HEADER_LEN..end - WAL_LINK_LEN]);
        let sum = wal_xxh3(&covered, WAL_SEED ^ n);
        b[at + WAL_CHECKSUM_AT..at + WAL_RECORD_HEADER_LEN].copy_from_slice(&sum.to_le_bytes());
        link = wal_xxh3(&sum.to_le_bytes(), link);
        b[end - WAL_LINK_LEN..end].copy_from_slice(&link.to_le_bytes());
    }
}

/// [`wal_reseal`] under `key`, which the header then holds.
pub fn wal_rekey(path: &Path, b: &mut [u8], key: u64) {
    b[WAL_KEY_AT..WAL_KEY_AT + 8].copy_from_slice(&key.to_le_bytes());
    wal_reseal(path, b);
}

/// The records of the segment at `path` up to the first whose `head_check`
/// or checksum does not verify under the key its header holds: the seqs of
/// each one's first and last op.
pub fn wal_verified(path: &Path, seg: &[u8]) -> Vec<(u64, u64)> {
    let mut sealed = seg.to_vec();
    wal_reseal(path, &mut sealed);
    wal_records(seg)
        .into_iter()
        .take_while(|&(at, _)| {
            let sums = at + WAL_HEAD_CHECK_AT..at + WAL_RECORD_HEADER_LEN;
            seg[sums.clone()] == sealed[sums]
        })
        .map(|(at, _)| {
            let seq = u64::from_le_bytes(seg[at + WAL_SEQ_AT..][..8].try_into().unwrap());
            let ops =
                u32::from_le_bytes(seg[at + WAL_RECORD_HEADER_LEN..][..4].try_into().unwrap());
            (seq, seq + u64::from(ops) - 1)
        })
        .collect()
}

/// The number N of the WAL segment file at `path`, from its name (`{n:016x}.log`): each record's
/// `head_check` is seeded with `WAL_HEAD_SEED ^ N` and its checksum with `WAL_SEED ^ N`.
pub fn wal_segment_number(path: &Path) -> u64 {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("a segment file name");
    assert!(
        name.len() == 20 && name.ends_with(".log"),
        "not a segment name: {name}"
    );
    u64::from_str_radix(&name[..16], 16).expect("a segment number")
}

/// A v2 WAL record image, written from the documented layout (not by the engine), for segment
/// `seg_n` (the number of its file): kind 1, flags 0, the given seq and `synced_end` (u32), a
/// `head_check` (the low 32 bits of XXH3-64 of bytes 0x00..0x14, seeded with `WAL_HEAD_SEED ^
/// seg_n`), a checksum over bytes 0x00..0x18 and `body` (seeded with `WAL_SEED ^ seg_n`), and the
/// link chained to `prev_link`. Both seeds also hold the store key `key` (0 for a segment of no
/// store). Returns the bytes and the link.
pub fn wal_v2_record(
    seq: u64,
    synced_end: u64,
    body: &[u8],
    seg_n: u64,
    key: u64,
    prev_link: u64,
) -> (Vec<u8>, u64) {
    let seg_n = seg_n ^ key;
    let mut h = (body.len() as u32).to_le_bytes().to_vec();
    h.extend_from_slice(&[2, 1, 0, 0]);
    h.extend_from_slice(&seq.to_le_bytes());
    h.extend_from_slice(&u32::try_from(synced_end).unwrap().to_le_bytes());
    let head_check = wal_xxh3(&h, WAL_HEAD_SEED ^ seg_n) as u32;
    h.extend_from_slice(&head_check.to_le_bytes());
    let mut covered = h.clone();
    covered.extend_from_slice(body);
    let checksum = wal_xxh3(&covered, WAL_SEED ^ seg_n);
    h.extend_from_slice(&checksum.to_le_bytes());
    h.extend_from_slice(body);
    let link = wal_xxh3(&checksum.to_le_bytes(), prev_link);
    h.extend_from_slice(&link.to_le_bytes());
    (h, link)
}

/// Whether rot at byte `off` of the WAL segment `seg` (its bytes before the rot) may lose synced
/// writes without an error. In the segment header, yes (see `crash.rs`). In a record D at `d`, only
/// if no later record proves that D had been synced: no record after D has a `synced_end` above
/// `d`. As `synced_end` never decreases within a segment, that is the last record's; when D is the
/// last record, its own `synced_end` is at most `d`. Past the last record, yes.
pub fn wal_rot_loss_allowed(seg: &[u8], off: usize) -> bool {
    if off < WAL_HEADER_LEN {
        return true;
    }
    let recs = wal_records(seg);
    let Some(&(d, _)) = recs.iter().find(|&&(a, b)| a <= off && off < b) else {
        return true;
    };
    let &(last, _) = recs.last().expect("D is a record");
    wal_synced_end(seg, last) <= d as u64
}

/// The `synced_end` field of the v2 record header at `at` in `seg`.
pub fn wal_synced_end(seg: &[u8], at: usize) -> u64 {
    u64::from(u32::from_le_bytes(
        seg[at + WAL_SYNCED_END_AT..at + WAL_SYNCED_END_AT + 4]
            .try_into()
            .unwrap(),
    ))
}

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

/// A table's page size.
pub const TABLE_PAGE: usize = 4096;

/// A table's bytes without what binds them to one object, so two tables built from the same entries
/// under different numbers (and nonces) are equal here. Zeroed are:
///
/// - in every 4 KiB page behind the frames and the dictionaries, the trailer's `object_id`
///   (`0xFE8..0xFF0`) and checksum (`0xFF8..0x1000`, seeded by the object);
/// - in the footer (the last page), `object_id` and `nonce` (`0x10..0x20`);
/// - the checksum in front of each frame, which is found where it verifies: a frame starts at a
///   multiple of 16.
///
/// The checksums of the pieces of a value over 16 KiB stay. A file that is not whole pages is kept
/// as it is.
pub fn table_content(b: &[u8]) -> Vec<u8> {
    let mut v = b.to_vec();
    if v.is_empty() || !v.len().is_multiple_of(TABLE_PAGE) {
        return v;
    }
    let f = v.len() - TABLE_PAGE;
    let u32_of = |at: usize| u32::from_le_bytes(v[f + at..f + at + 4].try_into().unwrap());
    let u64_of = |at: usize| u64::from_le_bytes(v[f + at..f + at + 8].try_into().unwrap());
    let seed = gluon_storage::page::ObjectIdentity {
        store_uuid: v[f + 0x20..f + 0x30].try_into().unwrap(),
        origin_shard: u32_of(0x30),
        object_id: u64_of(0x10),
        nonce: u64_of(0x18),
    }
    .seed();
    // `frame_pages`, then the filter's first page: the dictionaries lie between.
    let (frames, trailers) = (u32_of(0x38) as usize, u32_of(0x50) as usize);
    for (no, p) in v.chunks_mut(TABLE_PAGE).enumerate() {
        if no >= trailers {
            p[0xFE8..0xFF0].fill(0);
            p[0xFF8..0x1000].fill(0);
        } else if no < frames {
            let sum = |at: usize| {
                let seed = seed ^ ((no * TABLE_PAGE + at) / 16) as u64;
                xxhash_rust::xxh3::xxh3_64_with_seed(&p[at + 8..], seed).to_le_bytes()
            };
            let start = (0..TABLE_PAGE - 16)
                .step_by(16)
                .find(|&at| p[at..at + 8] == sum(at));
            if let Some(at) = start {
                p[at..at + 8].fill(0);
            }
        }
    }
    v[f + 0x10..f + 0x20].fill(0);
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
