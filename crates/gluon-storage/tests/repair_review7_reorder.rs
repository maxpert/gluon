//! Slice 059c re-review 6 (`the design notes` §21, §22):
//! the old WAL segments leave `wal/` after a committed repair one durable
//! removal at a time, so that no power loss, whatever subset of `wal/`'s
//! pending directory operations it keeps (G3, `SimFs::crash_keeping_dir_ops`),
//! lets a repair or an open replay a record past a damaged record of the
//! old chain. Ported from the reviewer's
//! `baselines/repair-poc-2026-12-17/review7_reorder_scratch.rs`.
//!
//! **Finding 1.** §19's fix removes the segments `T` down to `j` in
//! descending order and relies on a power loss keeping a prefix of those
//! removals. Under G3 a lone `remove j` can survive while `j + 1 ..= T`
//! stay: a `rebuild_manifest` repair then walks `w → T → … → j + 1` and
//! replays 755 records past the damage. The same holds for open's step 9.
//!
//! The stores are `repair_review6_link`'s (copied here): `wal_store` (the
//! fixture plus 2,000 synced puts of `zz` keys over WAL segments of
//! 64 KiB) with one bit flipped in the middle record of segment `j`:
//! `j = T - 1` (**BeforeTail**) or the middle segment at or above the
//! floor (**Middle**). The reference: a repair (manifest path) of a fork of
//! the untouched store, then a `rebuild_manifest` repair and a strict open.
//!
//! 1. [`g3_reordered_post_commit_wal_removals_then_rebuild_matches_the_reference`]:
//!    the post-commit pass of `retire_old_wal`.
//! 2. [`g3_reordered_open_step9_wal_removals_then_rebuild_matches_the_reference`]:
//!    open's step 9, on a store whose committed repair stopped its pass on
//!    an EIO, for the EIO on each segment of `j..=T` in turn.
//!
//! **The sweep** (both tests). The run (the repair, or the open) is first
//! recorded through a `HookFs` on a fork. Every event that removes or
//! renames away a file of `wal/` (for the repair, after its commit) is a
//! *removal event*; the power is cut at each removal event `a` and at
//! `a + 1` (the event right after it, so `a` itself is pending), on a
//! fresh fork. At each cut, of the pending directory operations
//! (`SimFs::pending_dir_ops`), those that remove or rename away a file of
//! `wal/` are the *`wal/` operations*; every other pending operation is
//! kept. The kept subsets of the `wal/` operations: every subset when
//! there are at most [`MAX_ENUM`], else each single operation and each
//! "all but one". Each subset is applied by `crash_keeping_dir_ops`, file
//! data drawn from each seed (`GLUON_CRASH_SEEDS`, default
//! [`DEFAULT_SEEDS`]; `GLUON_CRASH_SEED=s` replays one).
//!
//! **The check** of each image, by what is visible only (as
//! `repair_review6_link`):
//! - a strict open (of a fork) reads the reference's `zz` keys;
//! - then a `rebuild_manifest` repair and a strict open: no `zz` key at or
//!   past the damaged record's key reads; no missing `zz` key is followed
//!   by a present one; the `zz` keys that read equal the reference's; every
//!   fixture and `zz` key reads what it reads after the reference; the
//!   rebuild's `wal.records_merged` equals the reference rebuild's.
//!
//! Every failure names the store, the cut event, the kept operations and
//! the seed.
//!
//! Decisions the rulings did not settle:
//!
//! - **Cut points:** "each removal event" is read as both `a` (the removal
//!   fails, earlier ones pending) and `a + 1` (it was issued, the next
//!   event fails), for every post-commit removal or rename away of a
//!   `wal/` file, not only those of `j..=T`: the moves of the segments
//!   below `j` are part of the pass too. Event indices come from a
//!   recorded run of the same code, so the sweep does not depend on the
//!   fix's extra syncs; each cut checks it hit the recorded event.
//! - **Which operations vary:** only the pending `wal/` operations (a
//!   rename out of `wal/` is one, although `SimFs` logs it against its
//!   target directory). Every other pending operation is kept. Prefixes
//!   are included when every subset is enumerated (they are G3 images
//!   too, and cheap).
//! - **Step 9's store:** a committed repair whose post-commit removal (or
//!   move) of `wal/n` fails with EIO, for each `n` in `j..=T`. Under the
//!   descending order the pass stops there and leaves `n` and every lower
//!   old segment for open's step 9.
//! - **Seeds:** default [`DEFAULT_SEEDS`]. After the commit every file is
//!   synced, so the seed only draws the fate of data an open writes; the
//!   directory operations are chosen by the subset, not by the seed.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::Db;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio};
use repair_review2_util::{PUTS, reads, wal_dir, wal_segments, wal_store, zz_present};
use repair_util::{arc, dir, flip, opts, panic_text, ropts, seeds, state};
use verify_util::wal_records;

/// Enumerate every subset of at most this many pending `wal/` operations.
const MAX_ENUM: usize = 6;
/// Seeds per image by default (Small).
const DEFAULT_SEEDS: u64 = 1;
/// Failures named in a test's final message (all are counted).
const NAMED: usize = 12;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|b| **b).count()
}

/// The first missing `zz` key followed by a present one, and that one.
fn hole_then_present(v: &[bool]) -> Option<(usize, usize)> {
    let gap = v.iter().position(|b| !*b)?;
    let after = v[gap..].iter().position(|b| *b)? + gap;
    Some((gap, after))
}

// ───────────────────────────── the stores ─────────────────────────────

#[derive(Debug, Clone, Copy)]
enum Damage {
    /// The bad record is in `T - 1`.
    BeforeTail,
    /// The bad record is in the middle segment, at least one segment
    /// between it and `T`.
    Middle,
}

struct Store {
    name: String,
    fs: SimFs,
    /// The damaged segment `j` and the tail `T`.
    j: u64,
    t: u64,
    /// The segments `j..=T` (number, name).
    copied: Vec<(u64, String)>,
    /// The index of the `zz` key of the damaged record.
    first_lost: usize,
}

/// The first `zz` key (`zz` and eight digits) in `bytes`.
fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

fn store(d: Damage) -> Store {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    let name = format!("{d:?}");
    let i = match d {
        Damage::BeforeTail => segs.len().saturating_sub(2),
        Damage::Middle => segs.len() / 2,
    };
    let need = match d {
        Damage::BeforeTail => i + 2 == segs.len(),
        Damage::Middle => i + 2 < segs.len(),
    };
    assert!(
        segs.len() >= 3 && need,
        "test bug: {name}: segments at or above the floor {floor}: {:?}, damaged index {i}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (j, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {name}: {seg} holds {} records, want at least 4",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    let first_lost = zz_key_in(&orig[a..b])
        .unwrap_or_else(|| panic!("test bug: {name}: the damaged record of {seg} holds no zz key"));
    assert!(
        first_lost > 0 && first_lost < PUTS as usize,
        "test bug: {name}: the damaged record holds zz{first_lost}"
    );
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    let t = segs.last().map(|s| s.0).unwrap_or_default();
    let copied = segs[i..].iter().map(|s| (s.0, s.1.clone())).collect();
    Store {
        name,
        fs,
        j,
        t,
        copied,
        first_lost,
    }
}

impl Store {
    /// The name of the damaged segment `j`.
    fn j_name(&self) -> &str {
        &self.copied[0].1
    }
}

// ───────────────────────────── the reference ─────────────────────────────

struct Reference {
    /// The `zz` keys a strict open reads after the reference repair.
    zz: Vec<bool>,
    /// Every fixture and `zz` key's read after the reference rebuild.
    reads: Vec<Option<Vec<u8>>>,
    /// The reference rebuild's `wal.records_merged`.
    merged: u64,
}

fn must_repair(fs: &SimFs, ro: &RepairOptions, ctx: &str) -> RepairReport {
    repair(arc(fs), dir(), ro).unwrap_or_else(|e| panic!("{ctx}: repair returned Err: {e:?}"))
}

fn must_open(fs: &SimFs, ctx: &str) -> Db {
    Db::open(arc(fs), dir(), opts()).unwrap_or_else(|e| panic!("{ctx}: strict open: {e}"))
}

/// A repair of a fork of the untouched store, a strict open (of a fork),
/// then a `rebuild_manifest` repair and a strict open.
fn reference(s: &Store) -> Reference {
    let ctx = format!("{}: reference", s.name);
    let fs = s.fs.fork();
    let r0 = must_repair(&fs, &ropts(), &ctx);
    let zz = zz_present(&must_open(&fs.fork(), &ctx), &ctx);
    let want: Vec<bool> = (0..PUTS as usize).map(|i| i < s.first_lost).collect();
    assert!(
        r0.wal.records_merged > 0 && r0.lost() && zz == want,
        "reference: {}: the reference repair must merge WAL records, report a loss, and read \
         exactly the zz keys below the damaged record's zz{} (segment {:#x}, tail {:#x}): merged \
         {}, lost() {}, {} zz keys, first hole then present {:?}",
        s.name,
        s.first_lost,
        s.j,
        s.t,
        r0.wal.records_merged,
        r0.lost(),
        count(&zz),
        hole_then_present(&zz)
    );
    let rr = must_repair(&fs, &rebuild(), &format!("{ctx} rebuild"));
    let db = must_open(&fs, &format!("{ctx} rebuild"));
    let reads = reads(&db, &format!("{ctx} rebuild"));
    let zzr = zz_present(&db, &format!("{ctx} rebuild"));
    drop(db);
    assert!(
        zzr == zz,
        "{ctx}: a rebuild_manifest repair after a committed, unfaulted repair reads {} zz keys \
         (first hole then present {:?}), the repair {}",
        count(&zzr),
        hole_then_present(&zzr),
        count(&zz)
    );
    Reference {
        zz,
        reads,
        merged: rr.wal.records_merged,
    }
}

/// Both stores with their references.
fn stores() -> Vec<(Store, Reference)> {
    [Damage::BeforeTail, Damage::Middle]
        .into_iter()
        .map(|d| {
            let s = store(d);
            let r = reference(&s);
            (s, r)
        })
        .collect()
}

/// On the image `fs` of a committed repair that met a fault after its
/// commit: a strict open (of a fork) reads the reference's `zz` keys; then
/// a `rebuild_manifest` repair and a strict open give the reference's
/// outcome. Returns every violation.
fn check(fs: &SimFs, s: &Store, r: &Reference) -> Result<(), String> {
    let mut bad: Vec<String> = Vec::new();
    match Db::open(arc(&fs.fork()), dir(), opts()) {
        Err(e) => bad.push(format!("a strict open before the rebuild fails: {e}")),
        Ok(db) => {
            let zz = zz_present(&db, "open before the rebuild");
            if zz != r.zz {
                bad.push(format!(
                    "a strict open before the rebuild reads {} zz keys (first hole then \
                     present {:?}), the reference {}",
                    count(&zz),
                    hole_then_present(&zz),
                    count(&r.zz)
                ));
            }
        }
    }
    let r1 = match repair(arc(fs), dir(), &rebuild()) {
        Ok(r1) => r1,
        Err(e) => {
            bad.push(format!("the rebuild_manifest repair returned Err: {e:?}"));
            return Err(bad.join("; "));
        }
    };
    let db = match Db::open(arc(fs), dir(), opts()) {
        Ok(db) => db,
        Err(e) => {
            bad.push(format!("a strict open after the rebuild fails: {e}"));
            return Err(bad.join("; "));
        }
    };
    let zz = zz_present(&db, "open after the rebuild");
    let all = reads(&db, "open after the rebuild");
    drop(db);
    let past: Vec<usize> = (s.first_lost..PUTS as usize).filter(|&i| zz[i]).collect();
    if !past.is_empty() {
        bad.push(format!(
            "{} zz keys at or past the damaged record's zz{} read (first {:?}): records from \
             past the damage were replayed",
            past.len(),
            s.first_lost,
            &past[..past.len().min(4)]
        ));
    }
    if let Some((gap, after)) = hole_then_present(&zz) {
        bad.push(format!(
            "zz{gap} is missing but zz{after} reads: a state that never existed"
        ));
    }
    if zz != r.zz {
        bad.push(format!(
            "{} zz keys read, the reference {} ({} keys differ)",
            count(&zz),
            count(&r.zz),
            zz.iter().zip(&r.zz).filter(|(a, b)| a != b).count()
        ));
    }
    if all != r.reads {
        bad.push(format!(
            "{} of {} fixture and zz keys read otherwise than after the reference",
            all.iter().zip(&r.reads).filter(|(a, b)| a != b).count(),
            all.len()
        ));
    }
    if r1.wal.records_merged != r.merged {
        bad.push(format!(
            "the rebuild merged {} WAL records, the reference rebuild {}",
            r1.wal.records_merged, r.merged
        ));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} (rebuild report: records_merged {}, bytes_lost {}, lost() {})",
            bad.join("; "),
            r1.wal.records_merged,
            r1.wal.bytes_lost,
            r1.lost()
        ))
    }
}

// ───────────────────────────── the runs ─────────────────────────────

/// The run a sweep cuts.
#[derive(Debug, Clone, Copy)]
enum Pass {
    /// A repair with [`ropts`]; only events after its commit are cut.
    Repair,
    /// A strict `Db::open`; every event may be cut.
    Open,
}

fn run(pass: Pass, fs: Arc<dyn Fs>) -> Result<(), String> {
    match pass {
        Pass::Repair => repair(fs, dir(), &ropts())
            .map(|_| ())
            .map_err(|e| format!("{e:?}")),
        Pass::Open => Db::open(fs, dir(), opts())
            .map(drop)
            .map_err(|e| format!("{e:?}")),
    }
}

/// Whether `e` removes or renames away a file of `wal/`.
fn wal_out(e: &Ev<'_>) -> bool {
    match *e {
        Ev::Remove(p) | Ev::Rename(p, _) => p.parent() == Some(wal_dir().as_path()),
        _ => false,
    }
}

/// One recorded event: its description, and whether it is a removal event
/// of the sweep.
#[derive(Debug, Clone)]
struct Event {
    desc: String,
    removal: bool,
}

/// Every event `pass` issues on a fork of `base`, in order.
fn record(base: &SimFs, pass: Pass, ctx: &str) -> Vec<Event> {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let log: Arc<Mutex<Vec<Event>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let (c, log) = (commit.clone(), Arc::clone(&log));
        hook.set_hook(move |e| {
            let after = match pass {
                Pass::Repair => c.see(e) == Phase::Committed,
                Pass::Open => true,
            };
            log.lock().unwrap_or_else(|p| p.into_inner()).push(Event {
                desc: format!("{e:?}"),
                removal: after && wal_out(e),
            });
            Ok(())
        });
    }
    let res = run(pass, hook.clone() as Arc<dyn Fs>);
    hook.clear_hook();
    if let Err(e) = res {
        panic!("test bug: {ctx}: the recorded {pass:?} returned Err: {e}");
    }
    std::mem::take(&mut *log.lock().unwrap_or_else(|p| p.into_inner()))
}

/// A fork of `base` on which `pass` ran through a `HookFs` that cut power
/// at event `at` (that event fails), left powered off, and the
/// description of the event cut.
fn cut(base: &SimFs, pass: Pass, at: usize) -> (SimFs, Option<String>) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let n = Arc::new(AtomicUsize::new(0));
    let hit: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    {
        let (sim, n, hit) = (fs.clone(), Arc::clone(&n), Arc::clone(&hit));
        hook.set_hook(move |e| {
            if n.fetch_add(1, Ordering::Relaxed) == at {
                sim.cut_power();
                *hit.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!("{e:?}"));
                return Err(std::io::Error::other("power cut"));
            }
            Ok(())
        });
    }
    let _ = run(pass, hook.clone() as Arc<dyn Fs>);
    hook.clear_hook();
    let hit = hit.lock().unwrap_or_else(|p| p.into_inner()).clone();
    (fs, hit)
}

/// The cut points of a recorded run: each removal event and the event
/// right after it.
fn cut_points(log: &[Event]) -> Vec<usize> {
    let mut at: BTreeSet<usize> = BTreeSet::new();
    for (i, e) in log.iter().enumerate() {
        if e.removal {
            at.insert(i);
            if i + 1 < log.len() {
                at.insert(i + 1);
            }
        }
    }
    at.into_iter().collect()
}

/// Whether a pending operation (as `SimFs::pending_dir_ops` shows it)
/// removes or renames away a file of `wal/`.
fn is_wal_op(op: &str) -> bool {
    let w = wal_dir();
    let w = w.display();
    op.starts_with(&format!("remove {w}/")) || op.starts_with(&format!("rename {w}/"))
}

/// The subsets of `k` pending `wal/` operations to keep, as bit masks:
/// all of them up to [`MAX_ENUM`], else each single one and each "all but
/// one".
fn subsets(k: usize) -> Vec<u64> {
    if k <= MAX_ENUM {
        return (0..1u64 << k).collect();
    }
    let all = (1u64 << k) - 1;
    (0..k)
        .map(|i| 1u64 << i)
        .chain((0..k).map(|i| all & !(1u64 << i)))
        .collect()
}

// ───────────────────────────── the sweep ─────────────────────────────

/// Failures and coverage of one test.
#[derive(Default)]
struct Sweep {
    cases: usize,
    failed: Vec<String>,
}

impl Sweep {
    fn case(&mut self, ctx: String, f: impl FnOnce() -> Result<(), String>) {
        self.cases += 1;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let msg = match r {
            Ok(Ok(())) => return,
            Ok(Err(m)) => m,
            Err(p) => format!("panicked: {}", panic_text(p.as_ref())),
        };
        if self.failed.len() < NAMED {
            eprintln!("{ctx} FAILED: {msg}");
        }
        self.failed.push(format!("{ctx}: {msg}"));
    }

    /// Cuts `pass` on `base` at each cut point of its recorded run and
    /// checks every kept subset of the pending `wal/` operations, for every
    /// seed.
    fn sweep(&mut self, base: &SimFs, pass: Pass, s: &Store, r: &Reference, what: &str) {
        let log = record(base, pass, what);
        let ats = cut_points(&log);
        assert!(
            !ats.is_empty(),
            "{what}: the {pass:?} removed or moved no file of wal/ (§2.6 step 4)"
        );
        let want_j = format!("remove {}", wal_dir().join(s.j_name()).display());
        let mut removes_j = false;
        for at in ats {
            let (fs, hit) = cut(base, pass, at);
            assert!(
                hit.as_deref() == Some(log[at].desc.as_str()),
                "test bug: {what}: the cut at event {at} hit {hit:?}, the recorded run had {} \
                 there",
                log[at].desc
            );
            let pending = fs.pending_dir_ops();
            let wal_ops: Vec<usize> = (0..pending.len())
                .filter(|&i| is_wal_op(&pending[i]))
                .collect();
            removes_j |= wal_ops.iter().any(|&i| pending[i] == want_j);
            for mask in subsets(wal_ops.len()) {
                let keep: Vec<bool> = (0..pending.len())
                    .map(|i| match wal_ops.iter().position(|&w| w == i) {
                        Some(b) => mask & (1 << b) != 0,
                        None => true,
                    })
                    .collect();
                let kept: Vec<&str> = wal_ops
                    .iter()
                    .filter(|&&i| keep[i])
                    .map(|&i| pending[i].as_str())
                    .collect();
                for seed in seeds(DEFAULT_SEEDS) {
                    let ctx = format!(
                        "seed {seed}, {what}: power cut at event {at} ({}), keeping {kept:?} of \
                         the pending wal/ operations {:?}",
                        log[at].desc,
                        wal_ops
                            .iter()
                            .map(|&i| pending[i].as_str())
                            .collect::<Vec<_>>()
                    );
                    let keep = keep.clone();
                    self.case(ctx, || {
                        let img = fs.crash_keeping_dir_ops(
                            |i| keep.get(i).copied().unwrap_or(true),
                            &mut SimRng::new(seed ^ 0x059C_7001),
                        );
                        check(&img, s, r)
                    });
                }
            }
        }
        assert!(
            removes_j,
            "test bug: {what}: no cut left the removal of wal/{} pending",
            s.j_name()
        );
    }

    fn finish(self, what: &str) {
        eprintln!(
            "{what}: {} images checked, {} failing",
            self.cases,
            self.failed.len()
        );
        let past = self
            .failed
            .iter()
            .filter(|m| m.contains("records from past the damage were replayed"))
            .count();
        assert!(
            self.failed.is_empty(),
            "{what}: {} of {} images failing, {past} of them replaying records past the damage \
             (§21 finding 1: each old segment's removal must be \
             durable before the next one is issued, so that no subset of wal/'s pending \
             operations lets a repair or an open replay a record past the damaged record; replay \
             a seed with GLUON_CRASH_SEED=n); the first {}:\n{}",
            self.failed.len(),
            self.cases,
            self.failed.len().min(NAMED),
            self.failed[..self.failed.len().min(NAMED)].join("\n")
        );
    }
}

// ─────────────────── 1. the post-commit pass of retire_old_wal ───────────────────

#[test]
fn g3_reordered_post_commit_wal_removals_then_rebuild_matches_the_reference() {
    let what = "G3 reorder over the repair's post-commit removals of old WAL segments";
    let all = stores();
    let mut sw = Sweep::default();
    for (s, r) in &all {
        let name = format!(
            "{} (damaged {:#x}, tail {:#x}), the repair",
            s.name, s.j, s.t
        );
        sw.sweep(&s.fs, Pass::Repair, s, r, &name);
    }
    sw.finish(what);
}

// ─────────────────────────────── 2. open's step 9 ───────────────────────────────

/// A fork of the store after a repair whose post-commit removal or rename
/// of `wal/<name>` fails with EIO. The repair must return `Ok`.
fn eio_after_commit(s: &Store, name: &str, ctx: &str) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let hit = Arc::new(AtomicBool::new(false));
    {
        let (c, hit) = (commit.clone(), Arc::clone(&hit));
        let p = wal_dir().join(name);
        hook.set_hook(move |e| {
            let ph = c.see(e);
            match *e {
                Ev::Remove(a) | Ev::Rename(a, _) if ph == Phase::Committed && a == p => {
                    hit.store(true, Ordering::Relaxed);
                    Err(eio())
                }
                _ => Ok(()),
            }
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    assert!(
        hit.load(Ordering::Relaxed),
        "{ctx}: the repair never removed or moved wal/{name} after its commit (§2.6 step 4)"
    );
    if let Err(e) = res {
        panic!("{ctx}: the repair returned Err after its commit (review 1 H1): {e:?}");
    }
    fs
}

#[test]
fn g3_reordered_open_step9_wal_removals_then_rebuild_matches_the_reference() {
    let what = "G3 reorder over open's step 9 removals of old WAL segments";
    let all = stores();
    let mut sw = Sweep::default();
    for (s, r) in &all {
        for (n, name) in &s.copied {
            let ctx = format!(
                "{} (damaged {:#x}, tail {:#x}), EIO on the repair's post-commit removal of \
                 wal/{name} (segment {n:#x}), then open's step 9",
                s.name, s.j, s.t
            );
            let fs = eio_after_commit(s, name, &ctx);
            sw.sweep(&fs, Pass::Open, s, r, &ctx);
        }
    }
    sw.finish(what);
}
