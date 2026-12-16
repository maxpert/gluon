//! Slice 048a, acceptance §6.6: **crash** cycles with long-lived readers,
//! over `SimFs`, in `Manual` mode (deterministic; the `bg_crash` setting).
//!
//! # The workload
//!
//! Each seed runs [`CYCLES`] crash-and-recover cycles. A cycle opens the
//! store and runs random ops: synced puts and deletes (some with
//! 1,000-byte keys, so the manifest rolls at its 64 KiB minimum), flushes,
//! background steps, `compact`, and 1 to 3 holders (version pins and
//! positioned `DbIter`s) taken and dropped at random points, so that
//! compactions defer their inputs and purges run (after a drop, at the
//! next step, flush or compaction end). Iterators are stepped while held
//! and checked against the model at their seq.
//!
//! # The crash point
//!
//! Drawn per cycle: a cut after a random number of mutating `Fs` ops; or a
//! cut at the k-th table `remove` (a purge's or a compaction's), at the
//! `sync_dir` after a table remove, or at a manifest roll's `create`.
//! The image is a power loss or a process crash.
//!
//! # After reopen
//!
//! - every acknowledged (synced) write holds, and the write in flight
//!   either landed whole or not at all;
//! - no table the manifest names is missing (the open succeeds and every
//!   table loads);
//! - the store directory holds exactly the tables the manifest names, and
//!   no table a durable `RemoveTable` edit dropped is left anywhere (store
//!   or `lost/`).
//!
//! Plus the deterministic cut-point sweep of a deferred purge
//! (`iter_util::named::every_cut_point_of_a_deferred_purge`), with each
//! holder kind.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20; Medium 200),
//! `GLUON_CRASH_SEED=n` replays one. A failure names its seed. Before the
//! slice every seed hangs in its first compaction under a version pin
//! (the hang guard fails it) or fails at `Db::iter`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test iter_crash`.

mod bg_util;
mod iter_util;
mod rdel_e2e_util;

use std::collections::BTreeSet;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

use bg_util::{Ev, HookFs, panic_text, seeds};
use iter_util::named;
use iter_util::*;

const CYCLES: u32 = 4;
const MAX_OPS: u64 = 160;
const MAX_HOLDERS: usize = 3;
const SEED_GUARD: Duration = Duration::from_secs(60);

fn options() -> Options {
    let mut o = pin_opts(Background::Manual);
    o.memtable_bytes = 24 << 10;
    o.table_bytes = 32 << 10;
    o.level_base_bytes = 96 << 10;
    o.level_multiplier = 4;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 64;
    o.max_imms = 2;
    o.sync_writes = true;
    o.max_manifest_bytes = 64 << 10;
    o
}

/// Where a cycle cuts power.
#[derive(Debug, Clone, Copy)]
enum Cut {
    /// After this many more mutating ops.
    After(u64),
    /// At the k-th (0-based) remove of a table file.
    Remove(u64),
    /// At the k-th `sync_dir` of the store directory that follows a table
    /// remove.
    SyncDirAfterRemove(u64),
    /// At the k-th creation of a manifest (a roll).
    Roll(u64),
}

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![b"".to_vec(), vec![0xFF; 8], b"a".to_vec()];
    for i in 0..40 {
        u.push(format!("key{i:03}").into_bytes());
    }
    for i in 0..6u32 {
        let mut k = vec![b'L'; 1000];
        k[996..].copy_from_slice(&i.to_be_bytes());
        u.push(k);
    }
    u
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(12) {
        0 => 0,
        1 => 600 + rng.below(1200),
        _ => 1 + rng.below(80),
    };
    let b = rng.next_u64() as u8;
    (0..n).map(|i| b.wrapping_add(i as u8)).collect()
}

/// The write in flight when a cycle stopped: key, and value (`None`: a
/// delete).
type Pending = Option<(Vec<u8>, Option<Vec<u8>>)>;

/// One cycle on `sim`: runs until the cut (or `MAX_OPS`), then cuts power.
fn cycle(
    sim: &SimFs,
    o: &Options,
    rng: &mut SimRng,
    vm: &mut VModel,
    last: &mut Seq,
    pending: &mut Pending,
    ctx: &str,
) {
    let cut = match rng.below(5) {
        0 => Cut::Remove(rng.below(4)),
        1 => Cut::SyncDirAfterRemove(rng.below(3)),
        2 => Cut::Roll(0),
        _ => Cut::After(rng.below(600)),
    };
    let hook = HookFs::over(sim);
    {
        let sim = sim.clone();
        let removes = AtomicU64::new(0);
        let after_remove = AtomicU64::new(0);
        let saw_remove = std::sync::atomic::AtomicBool::new(false);
        let rolls = AtomicU64::new(0);
        hook.set_hook(move |ev| {
            let hit = match (cut, ev) {
                (Cut::Remove(k), Ev::Remove(p)) if number_of(p).is_some() => {
                    saw_remove.store(true, Ordering::SeqCst);
                    removes.fetch_add(1, Ordering::SeqCst) == k
                }
                (Cut::SyncDirAfterRemove(_), Ev::Remove(p)) if number_of(p).is_some() => {
                    saw_remove.store(true, Ordering::SeqCst);
                    false
                }
                (Cut::SyncDirAfterRemove(k), Ev::SyncDir(p))
                    if *p == Path::new(DIR) && saw_remove.swap(false, Ordering::SeqCst) =>
                {
                    after_remove.fetch_add(1, Ordering::SeqCst) == k
                }
                (Cut::Roll(k), Ev::Create(p)) if is_manifest(p) => {
                    rolls.fetch_add(1, Ordering::SeqCst) == k
                }
                _ => false,
            };
            if hit {
                sim.cut_power();
                return Err(io::Error::other("power cut by the hook"));
            }
            Ok(())
        });
    }
    if let Cut::After(n) = cut {
        sim.cut_power_after(n);
    }
    let _ = run_ops(hook, o, rng, vm, last, pending, ctx);
    sim.cut_power();
}

/// The cycle's ops; stops at the first error.
fn run_ops(
    hook: Arc<HookFs>,
    o: &Options,
    rng: &mut SimRng,
    vm: &mut VModel,
    last: &mut Seq,
    pending: &mut Pending,
    ctx: &str,
) -> gluon_storage::Result<()> {
    let u = universe();
    let db = Db::open(hook, Path::new(DIR), o.clone())?;
    let mut holders: Vec<(Holder<'_>, Seq)> = Vec::new();
    for op in 0..MAX_OPS {
        let ctx = format!("{ctx}, op {op}");
        if db.shape().imms > 0 {
            while db.run_background_once()? {}
        }
        match rng.below(100) {
            0..=39 => {
                let k = u[rng.below(u.len() as u64) as usize].clone();
                let mut b = WriteBatch::new();
                let v = (!rng.chance(1, 5)).then(|| rand_value(rng));
                match &v {
                    Some(v) => b.put(&k, v),
                    None => b.delete(&k),
                };
                *pending = Some((k.clone(), v.clone()));
                let seq = db.write(&b, true)?;
                *pending = None;
                *last = seq;
                match v {
                    Some(v) => vm.put(&k, &v, seq),
                    None => vm.del(&k, seq),
                }
            }
            40..=49 => db.flush()?,
            50..=59 => {
                db.run_background_once()?;
            }
            60..=63 => db.compact()?,
            64..=73 => {
                if holders.len() < MAX_HOLDERS {
                    let h = if rng.chance(1, 2) {
                        Holder::Version(db.pin_version())
                    } else {
                        let mut it = db.iter(IterOptions::default())?;
                        it.seek_to_first()?;
                        Holder::Iter(it)
                    };
                    holders.push((h, *last));
                }
            }
            74..=83 => {
                if !holders.is_empty() {
                    let i = rng.below(holders.len() as u64) as usize;
                    drop(holders.swap_remove(i));
                }
            }
            _ => {
                if !holders.is_empty() {
                    let i = rng.below(holders.len() as u64) as usize;
                    let (h, seq) = &mut holders[i];
                    if let Some(it) = h.iter() {
                        let got = walk_all(it)?;
                        assert_pairs(
                            &got,
                            &pairs(&vm.at(*seq)),
                            &format!("{ctx}: a held iterator at seq {seq}"),
                        );
                    }
                }
            }
        }
    }
    drop(holders);
    db.run_background_once()?;
    Ok(())
}

/// Reopens the crash image and checks it (see the module docs); folds the
/// write in flight into the model as the image has it.
fn recover(
    img: &SimFs,
    o: &Options,
    vm: &mut VModel,
    last: &mut Seq,
    pending: &mut Pending,
    ctx: &str,
) {
    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let dead: BTreeSet<u64> = gluon_storage::manifest::recover_with_removed(&fs, Path::new(DIR))
        .map(|(_, removed)| removed)
        .unwrap_or_default();
    let mut ro = o.clone();
    ro.background = Background::Inline;
    let db = Db::open(Arc::clone(&fs), Path::new(DIR), ro)
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: a table the manifest names is missing: {e}"));
    let named = manifest_numbers(&fs).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let on_disk = table_numbers(&*fs);
    assert_eq!(
        on_disk, named,
        "{ctx}: the table files in the store after the open differ from the manifest's"
    );
    for n in &dead {
        let name = format!("{n:016x}.gtb");
        assert!(
            !on_disk.contains(n) && !db.lost_files().iter().any(|l| l.starts_with(&name)),
            "{ctx}: table {name}, dropped by a durable edit, is still on disk after the open \
             (lost/: {:?})",
            db.lost_files()
        );
    }
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let mut want = vm.at(*last);
    if let Some((k, v)) = pending.take() {
        let landed = match &v {
            Some(v) => got.iter().any(|(gk, gv)| gk == &k && gv == v),
            None => !got.iter().any(|(gk, _)| gk == &k),
        };
        if landed {
            *last += 1;
            match &v {
                Some(v) => {
                    vm.put(&k, v, *last);
                    want.insert(k, v.clone());
                }
                None => {
                    vm.del(&k, *last);
                    want.remove(&k);
                }
            }
        }
    }
    assert_pairs(
        &got,
        &pairs(&want),
        &format!("{ctx}: acknowledged writes after the reopen"),
    );
    // The model's seqs restart from the store's: the next cycle's writes
    // get seqs above every recovered one, so keep the model's order by
    // collapsing it to the recovered state.
    let mut fresh = VModel::default();
    for (k, v) in &want {
        fresh.put(k, v, 0);
    }
    *vm = fresh;
    *last = 0;
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the reopen: {e}"));
}

fn crash_cycles(seed: u64) {
    let ctx = format!("seed {seed}");
    within_for(&ctx.clone(), SEED_GUARD, move || {
        let o = options();
        let mut rng = SimRng::new(seed ^ 0x048A_C4A5);
        let mut sim = SimFs::new();
        let mut vm = VModel::default();
        let mut last: Seq = 0;
        let mut pending: Pending = None;
        for c in 0..CYCLES {
            let ctx = format!("{ctx}, cycle {c}");
            cycle(&sim, &o, &mut rng, &mut vm, &mut last, &mut pending, &ctx);
            let kind = if rng.chance(1, 2) {
                CrashKind::PowerLoss
            } else {
                CrashKind::Process
            };
            let img = sim.crash(kind, &mut rng);
            recover(
                &img,
                &o,
                &mut vm,
                &mut last,
                &mut pending,
                &format!("{ctx} ({kind:?})"),
            );
            sim = img;
        }
    })
}

/// The model's seqs: within a cycle they are the store's; across a reopen
/// the model collapses to the recovered state at seq 0 (see [`recover`]),
/// and every later write's seq is above it.
#[test]
fn crash_cycles_with_long_lived_readers() {
    for seed in seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 20) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| crash_cycles(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

#[test]
fn every_cut_point_of_a_deferred_purge_version_pin() {
    named::every_cut_point_of_a_deferred_purge(PinKind::Version);
}

#[test]
fn every_cut_point_of_a_deferred_purge_iterator() {
    named::every_cut_point_of_a_deferred_purge(PinKind::Iter);
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `iter_crash`: iterators across compactions whose inputs carry fragments.
#[test]
fn range_deletes_iterators_across_carrying_compactions() {
    rdel_e2e_util::crash_cases::iterators_across_carrying_compactions();
}

// ---------------------------------------------------------------------------
// Slice 049e §5.7: compaction GC (new functions only; the cases live in
// `rdel_gc_util/crash_cases.rs`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

#[path = "rdel_gc_util/crash_cases.rs"]
mod rdel_gc_crash;

/// Slice 049e §5.7 `iter_crash`: iterators held across compactions that skip inputs (deferred, then purged).
#[test]
fn range_deletes_gc_iterators_across_skipping_compactions() {
    rdel_gc_crash::iterators_across_skipping_compactions();
}
