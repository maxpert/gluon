//! Slice 029, acceptance 3 ("crash suites stay green"), with the table
//! cache under pressure: crash and recover cycles over `SimFs` with
//! `max_open_files = 4`, so flushes, compactions and reads evict and
//! reopen tables all the time, and a crash can land between a compaction's
//! manifest edit and the deletion of inputs a cached or evicted table
//! still names.
//!
//! Each seed runs several cycles in `Inline` or `Manual` mode (by seed).
//! A cycle opens the store, checks it against the model (every key, a full
//! scan, and every table of the version through
//! `Db::check_table_cache`), then runs random synced writes, reads, scans,
//! background steps, flushes and compactions, with a power cut planned
//! after a random number of mutating operations (or none). The first
//! failed operation ends the cycle. The cycle ends in a power loss, a
//! process crash, or a process crash then a power loss of its image.
//!
//! Every write is synced, so after recovery the store must equal the model
//! of every acknowledged write, plus or minus the one write that failed
//! (it may or may not have reached the WAL). Reads before the cut must
//! never fail.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20), `GLUON_CRASH_SEED=n` replays
//! one. A failure names its seed. The existing crash suites
//! (`crash.rs`, `bg_crash.rs`, `compact_all_crash.rs`, ...) run at 200
//! seeds in the gate, as acceptance 3 asks.
//!
//! Slice 030 knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`),
//! all off by default:
//!
//! - `tears`: the model knobs on every `SimFs` (G5, G6, G9);
//! - `open-cut`: an open may be cut anywhere (measured on a fork), then
//!   crashed and retried (G1);
//! - `faults`: a cycle, or an open, may arm one `fail_next` fault (G2,
//!   G10). A failed write or step ends the cycle as a cut does (the store
//!   poisons), then the store reopens in the same boot or after a crash; a
//!   failed read is just an error; a failed open is retried. After a fault
//!   on a sync fires, the reopen or retry always follows a power loss
//!   (`audit_util::power_loss`): never the same boot, never a process
//!   crash (maintainer ruling, slice 030);
//! - `rot`: a crash may flip one synced bit of a store file (G8). The
//!   reopen or a read may then fail with `Corruption`, and a recovery may
//!   differ from the model only if the flip hit a WAL segment's header or
//!   newest record; either ends the seed, and so does a verified rot.
//! - `full` (slice 032; not part of `all`): a cycle may start by filling
//!   the disk (`audit_util::fill_disk`). A call that then fails for lack of
//!   space, with no other fault, must fail with `NoSpace` (or `Poisoned`);
//!   it ends the cycle as a fault that is not a sync's does. An open on the
//!   full disk may fail only with `NoSpace`; then the filler goes and the
//!   capacity is lifted (`audit_util::free_disk`), and the open must
//!   succeed. Recovery is checked against the model as always. Slice 031
//!   (the 032 harness low): an open may also succeed over a `Read` fault
//!   on `CURRENT` that the read-back after a rename onto `CURRENT` ran out
//!   of space consumed, having released `RESERVE`
//!   (`audit_util::read_back_tolerance`), and nothing wider.
//!
//! Slice 031 (maintainer ruling 1): a paranoid open's refusal of a
//! damaged WAL tail is accepted only as a WAL v1 tail refusal
//! (`audit_util::open_tolerating_v1_tail`): every byte the crash image
//! changed in that segment lies at or past its synced length, and the same
//! image then opens with `paranoid_checks` off and is checked against the
//! model as always. Counted as `v1_tail_refusals`. WAL v2's synced-length
//! watermark removes the need (format track).
//!
//! Slice 031 knobs (part of `all`, off by default):
//!
//! - `reorder` (G3), `stale` (G4) and `torn-sector` (G14), honoured:
//!   device models on every `SimFs` of the run, applied at each power loss;
//! - `evict` (G7), not honoured: the only failed syncs here are `faults`
//!   on a sync, and after one only a power loss precedes the reopen
//!   (slice 030 ruling), so no process image or same-boot reopen ever holds
//!   a lost write to evict (its firing counter stays 0). `crash.rs`,
//!   `bg_crash.rs` and `durability_g7_evict.rs` cover eviction.
//!
//! Each run prints how many images each of these knobs changed (review
//! L5).

mod audit_util;
mod table_cache_util;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use audit_util::{
    FaultPlan, Knobs, ReserveTolerance, check_failed_open, current_rename_rejections, disk_filled,
    evict_same_boot, fill_disk, free_disk, is_no_space, open_ops, open_tolerating_v1_tail,
    paranoid, power_loss, read_back_tolerance, reserve_absent_or_partial, reserve_full_size,
    reserve_len, reserve_size, reserve_tolerance, wal_records,
};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};
use table_cache_util::*;

const MAX_OPEN: usize = 4;
const KEYS: u64 = 600;
const CYCLES: u64 = 4;

fn options(mode: Background, cache: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 4 << 10;
    o.wal_segment_bytes = 16 << 10;
    o.block_bytes = 256;
    o.table_bytes = 1 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 1;
    o.level_base_bytes = 8 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = if cache { 16 << 10 } else { 0 };
    o.background = mode;
    o.sync_writes = true;
    o.max_open_files = Some(MAX_OPEN);
    o
}

/// Slice 032 (`full` knob): a call failed on a full disk with no other
/// fault; it must fail with `NoSpace`, or `Poisoned` once poisoned.
fn check_full_err(e: &Error, ctx: &str) {
    assert!(
        is_no_space(e) || matches!(e, Error::Poisoned),
        "{ctx}: a call failed on a full disk with {e:?}; want NoSpace (slice 032)"
    );
}

fn key(i: u64) -> Vec<u8> {
    match i {
        0 => Vec::new(),
        1 => vec![0xFF; 8],
        _ => format!("r{i:04}").into_bytes(),
    }
}

fn crash(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    match rng.below(3) {
        0 => fs.crash(CrashKind::PowerLoss, rng),
        1 => fs.crash(CrashKind::Process, rng),
        _ => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// Slice 032 (not asserted), see [`open_store`]: opens that succeeded over
/// an injected `StorageFull` by releasing `RESERVE` and rerunning (ruling
/// 4' (a)); opens that succeeded without `RESERVE` after such a fault on
/// it (4' (b)); and later opens that recreated it at full size.
static RESERVE_RELEASED: AtomicU64 = AtomicU64::new(0);
static RESERVE_MISSING: AtomicU64 = AtomicU64::new(0);
static RESERVE_RECREATED: AtomicU64 = AtomicU64::new(0);
/// Slice 031 (not asserted): opens that succeeded over a fault the
/// `CURRENT` read-back consumed (`audit_util::read_back_tolerance`).
static READ_BACK: AtomicU64 = AtomicU64::new(0);

/// Slice 030: opens the store on `sim`, with an aimed cut (`open-cut`) or
/// a fault (`faults`) in the open, crashing or retrying as needed. `None`
/// if the open refused a rot with `Corruption`.
///
/// Slice 032: `reserve_due` is set when an open succeeded without
/// `RESERVE` after a fault on it (ruling 4' (b)); the next open with free
/// space and no fault must recreate it at full size, and clears it.
fn open_store(
    knobs: &Knobs,
    sim: &mut SimFs,
    rng: &mut SimRng,
    o: &Options,
    rotted: bool,
    reserve_due: &mut bool,
    ctx: &str,
) -> Option<Db> {
    for tries in 0..64 {
        let aimed = knobs.open_cut && tries < 3 && rng.chance(1, 3);
        if aimed {
            let total = open_ops(sim, |f| {
                open(CapFs::new(Arc::new(f.clone()), u64::MAX).arc(), o.clone()).is_ok()
            });
            sim.cut_power_after(rng.below(total + 1));
        }
        // Slice 032 (ruling 3): `RESERVE` before the open, read before a
        // fault is armed (a read could fire it).
        let reserve_before = reserve_len(sim, Path::new(DIR));
        let rejections_before = current_rename_rejections(sim, Path::new(DIR));
        let faulted = knobs.faults && tries < 3 && rng.chance(1, 4);
        let base = sim.faults_fired();
        let plan = if faulted {
            let plan = FaultPlan::random(rng);
            let record = plan.arm(sim, rng.next_u64());
            Some((plan, record))
        } else {
            None
        };
        let fs = CapFs::new(Arc::new(sim.clone()), u64::MAX);
        // Slice 031 (ruling 1): a WAL v1 tail refusal is accepted.
        let r = open_tolerating_v1_tail(knobs, sim, Path::new(DIR), |p| {
            open(fs.arc(), paranoid(o.clone(), p))
        });
        let fired = sim.faults_fired() > base;
        // A failed sync: no retry before a power loss (module docs).
        let sync_fired = fired && plan.as_ref().is_some_and(|(p, _)| p.fails_sync());
        sim.clear_faults();
        if sim.is_powered_off() {
            drop(r);
            *sim = if sync_fired {
                power_loss(sim, rng)
            } else {
                crash(sim, rng)
            };
            continue;
        }
        if aimed {
            sim.cut_power_after(u64::MAX);
        }
        match r {
            Ok(db) => {
                // Slice 032 (maintainer ruling 4'): an open may succeed
                // over a fired fault only (a) by releasing `RESERVE` and
                // rerunning, or (b) without `RESERVE`, when the fault was
                // out of space on `RESERVE` itself.
                let report = db.recovery_report();
                let dir = Path::new(DIR);
                let tolerance = match &plan {
                    Some((p, record)) if fired => {
                        let on = record.fired_on();
                        let t = reserve_tolerance(p, on.as_deref(), dir, &report);
                        // Slice 031 (the 032 harness low): the CURRENT
                        // read-back after a rename onto CURRENT that ran
                        // out of space consumed the fault.
                        let read_back = t.is_none()
                            && read_back_tolerance(
                                p,
                                on.as_deref(),
                                dir,
                                &report,
                                current_rename_rejections(sim, dir) - rejections_before,
                            );
                        if read_back {
                            READ_BACK.fetch_add(1, Ordering::Relaxed);
                        }
                        assert!(
                            t.is_some() || read_back,
                            "{ctx}: open succeeded over an injected fault (fired on {on:?}, \
                             reserve_released {}, reserve_missing {})",
                            report.reserve_released,
                            report.reserve_missing
                        );
                        t
                    }
                    _ => None,
                };
                let size = reserve_size(o);
                match tolerance {
                    Some(ReserveTolerance::Released) => {
                        RESERVE_RELEASED.fetch_add(1, Ordering::Relaxed);
                    }
                    Some(ReserveTolerance::Missing) => {
                        RESERVE_MISSING.fetch_add(1, Ordering::Relaxed);
                        reserve_absent_or_partial(sim, dir, size)
                            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                        *reserve_due = true;
                    }
                    None if *reserve_due && !fired && !disk_filled(sim) => {
                        // The next open with free space and no fault.
                        assert!(
                            !report.reserve_missing,
                            "{ctx}: an open with free space reported RESERVE missing"
                        );
                        reserve_full_size(sim, dir, size).unwrap_or_else(|e| {
                            panic!("{ctx}: the open after RESERVE went missing: {e}")
                        });
                        RESERVE_RECREATED.fetch_add(1, Ordering::Relaxed);
                        *reserve_due = false;
                    }
                    None => {}
                }
                return Some(db);
            }
            Err(e) if fired => {
                // Slice 032 (ruling 3): a create_dir before the lock is not
                // retried and leaves RESERVE alone.
                if let Some((p, record)) = &plan {
                    let dir = Path::new(DIR);
                    let on = record.fired_on();
                    let after = reserve_len(sim, dir);
                    check_failed_open(p, on.as_deref(), dir, &e, reserve_before, after)
                        .unwrap_or_else(|why| panic!("{ctx}: {why}"));
                }
                if sync_fired {
                    *sim = power_loss(sim, rng);
                } else if rng.chance(1, 2) {
                    *sim = crash(sim, rng);
                }
            }
            Err(Error::Corruption(_)) if rotted => return None,
            Err(e) if knobs.full && disk_filled(sim) => {
                // Slice 032: only NoSpace; once the filler goes, the open
                // must succeed.
                assert!(
                    is_no_space(&e),
                    "{ctx}: an open on a full disk failed with {e:?}; want NoSpace (slice 032)"
                );
                free_disk(sim);
            }
            Err(e) => panic!("{ctx}: open after a crash: {e}"),
        }
    }
    panic!("{ctx}: the open never succeeded");
}

/// Slice 030 (`rot` knob): flips one synced bit of a store file of `sim`;
/// returns `Some((loss allowed, what))` if it did (see `crash.rs`,
/// `rot_loss_allowed`).
fn maybe_rot(knobs: &Knobs, sim: &SimFs, rng: &mut SimRng) -> Option<(bool, String)> {
    if !knobs.rot || !rng.chance(1, 4) {
        return None;
    }
    let dir = std::path::Path::new("/db");
    let wal_dir = dir.join("wal");
    let before = audit_util::tree(sim, &wal_dir);
    let store = |p: &std::path::Path| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        (p.parent() == Some(dir)
            && (name.ends_with(".gtb") || name.starts_with("MANIFEST-") || name == "CURRENT"))
            || (p.parent() == Some(&*wal_dir) && name.ends_with(".log"))
    };
    let r = sim.rot(rng, store)?;
    let off = r.offset as usize;
    let allowed = before.get(&r.path).is_some_and(|seg| {
        off < audit_util::WAL_HEADER_LEN
            || wal_records(seg)
                .last()
                .is_none_or(|&(start, _)| off >= start)
    });
    Some((allowed, format!("{r:?} (loss allowed: {allowed})")))
}

/// Whether the store equals `m` (full scan and every key's `get`).
fn equals(db: &Db, m: &Model) -> Result<(), String> {
    let got = db.scan(b"", None, usize::MAX).map_err(|e| e.to_string())?;
    let want = pairs(m);
    if got != want {
        return Err(format!("full scan: {}", diff(&got, &want)));
    }
    for i in 0..KEYS {
        let k = key(i);
        let g = db.get(&k).map_err(|e| e.to_string())?;
        if g.as_ref() != m.get(&k) {
            return Err(format!("get {}", show(&k)));
        }
    }
    Ok(())
}

/// Runs one seed; returns the tables the cache evicted over its cycles
/// and the most tables a version held at any sampled point (after each
/// open and each operation).
fn crash_cycles(seed: u64) -> (u64, usize) {
    let mut rng = SimRng::new(seed ^ 0xC4A5);
    let mode = if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let cache = rng.chance(1, 2);
    let knobs = Knobs::from_env();
    let mut sim = knobs.sim();
    // Slice 030: `Some((loss allowed, what))` once a rot was applied.
    let mut rot: Option<(bool, String)> = None;
    let mut model = Model::new();
    // The model with the failed write applied, if a write failed.
    let mut maybe: Option<Model> = None;
    let mut evicted = 0u64;
    let mut peak_tables = 0usize;
    let mut reserve_due = false;
    for cycle in 0..CYCLES {
        let ctx = match &rot {
            None => format!("{mode:?}, cache {cache}, cycle {cycle}"),
            Some((_, r)) => format!("{mode:?}, cache {cache}, cycle {cycle}, after rot {r}"),
        };
        let Some(db) = open_store(
            &knobs,
            &mut sim,
            &mut rng,
            &options(mode, cache),
            rot.is_some(),
            &mut reserve_due,
            &ctx,
        ) else {
            return (evicted, peak_tables);
        };
        // Slice 030: after a rot, a read may refuse it, and an allowed loss
        // may leave the store below the model; either ends the seed.
        let excused = |e: &str| {
            rot.as_ref()
                .is_some_and(|(allowed, _)| *allowed || e.contains("corruption"))
        };
        // Recovery: the acknowledged writes, plus or minus the failed one.
        match (equals(&db, &model), maybe.take()) {
            (Ok(()), _) => {}
            (Err(e), Some(m)) => {
                if let Err(e2) = equals(&db, &m) {
                    if excused(&e) && excused(&e2) {
                        return (evicted, peak_tables);
                    }
                    panic!(
                        "{ctx}: recovered store is neither state: without the failed write: {e}; \
                         with it: {e2}"
                    );
                }
                model = m;
            }
            (Err(e), None) if excused(&e) => return (evicted, peak_tables),
            (Err(e), None) => panic!("{ctx}: recovered store differs from the model: {e}"),
        }
        if rot.is_some() {
            // Slice 030: the rot is verified; the seed ends.
            return (evicted, peak_tables);
        }
        let tables = table_count(&db) as u64;
        peak_tables = peak_tables.max(tables as usize);
        assert_eq!(
            db.check_table_cache()
                .unwrap_or_else(|e| panic!("{ctx}: check_table_cache after recovery: {e}")),
            tables,
            "{ctx}: check_table_cache visits every table"
        );

        // Slice 032 (`full` knob): may fill the disk.
        if knobs.full && !disk_filled(&sim) && rng.chance(1, 3) {
            let len = 1 + rng.below(64 << 10);
            let free = rng.below(16 << 10);
            fill_disk(&sim, len, free);
        }
        let full_base = sim.full_rejections();
        if rng.chance(2, 3) {
            sim.cut_power_after(rng.below(400));
        }
        // Slice 030 (`faults` knob): one fault this cycle.
        let base = sim.faults_fired();
        let plan = if knobs.faults && rng.chance(1, 4) {
            let plan = FaultPlan::random(&mut rng);
            plan.arm(&sim, seed ^ cycle);
            Some(plan)
        } else {
            None
        };
        // Slice 032: the disk ran out of space, with no other fault.
        let full_only = |sim: &SimFs| {
            knobs.full
                && sim.full_rejections() > full_base
                && !sim.is_powered_off()
                && sim.faults_fired() <= base
        };
        let down = |sim: &SimFs| {
            sim.is_powered_off()
                || sim.faults_fired() > base
                || (knobs.full && sim.full_rejections() > full_base)
        };
        'ops: for op in 0..250 {
            peak_tables = peak_tables.max(table_count(&db));
            match rng.below(12) {
                0..=5 => {
                    let n = 1 + rng.below(6);
                    let mut b = WriteBatch::new();
                    let mut next = model.clone();
                    for _ in 0..n {
                        let i = rng.below(KEYS);
                        if rng.chance(1, 5) {
                            b.delete(&key(i));
                            next.remove(&key(i));
                        } else {
                            let mut v = format!("{seed}/{cycle}/{op}/{i}/").into_bytes();
                            v.resize(20 + rng.below(120) as usize, b'z');
                            b.put(&key(i), &v);
                            next.insert(key(i), v);
                        }
                    }
                    if mode == Background::Manual {
                        // Make room so the write does not wait forever.
                        loop {
                            let s = db.shape();
                            let l0 = s.tables.first().copied().unwrap_or(0);
                            if s.imms < 1 && l0 < 4 {
                                break;
                            }
                            match db.run_background_once() {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(e) if down(&sim) => {
                                    if full_only(&sim) {
                                        check_full_err(&e, &ctx);
                                    }
                                    break 'ops;
                                }
                                Err(e) => panic!("{ctx}: background step: {e}"),
                            }
                        }
                    }
                    match db.write(&b, true) {
                        Ok(_) => model = next,
                        Err(e) => {
                            assert!(down(&sim), "{ctx}: write failed with power on: {e}");
                            if full_only(&sim) {
                                check_full_err(&e, &ctx);
                            }
                            maybe = Some(next);
                            break 'ops;
                        }
                    }
                }
                6..=7 => {
                    let k = key(rng.below(KEYS));
                    let got = match db.get(&k) {
                        Ok(got) => got,
                        // Slice 030: a read the fault failed.
                        Err(_) if down(&sim) => continue,
                        Err(e) => panic!("{ctx}: get {}: {e}", show(&k)),
                    };
                    assert_eq!(got.as_ref(), model.get(&k), "{ctx}: get {}", show(&k));
                }
                8 => {
                    let start = key(rng.below(KEYS));
                    let limit = 1 + rng.below(300) as usize;
                    let got = match db.scan(&start, None, limit) {
                        Ok(got) => got,
                        Err(_) if down(&sim) => continue,
                        Err(e) => panic!("{ctx}: scan: {e}"),
                    };
                    let want = model_scan(&model, &start, None, limit);
                    if got != want {
                        panic!("{ctx}: scan: {}", diff(&got, &want));
                    }
                }
                9 => match db.run_background_once() {
                    Ok(_) => {}
                    Err(e) if down(&sim) => {
                        if full_only(&sim) {
                            check_full_err(&e, &ctx);
                        }
                        break 'ops;
                    }
                    Err(e) => panic!("{ctx}: background step: {e}"),
                },
                10 => match db.flush() {
                    Ok(()) => {}
                    Err(e) if down(&sim) => {
                        if full_only(&sim) {
                            check_full_err(&e, &ctx);
                        }
                        break 'ops;
                    }
                    Err(e) => panic!("{ctx}: flush: {e}"),
                },
                _ => match db.compact() {
                    Ok(()) => {}
                    Err(e) if down(&sim) => {
                        if full_only(&sim) {
                            check_full_err(&e, &ctx);
                        }
                        break 'ops;
                    }
                    Err(e) => panic!("{ctx}: compact: {e}"),
                },
            }
        }
        peak_tables = peak_tables.max(table_count(&db));
        evicted += db.table_cache_stats().evicted;
        drop(db);
        // Slice 032: running out of space is a fault that is not a sync's.
        let fired = sim.faults_fired() > base || (knobs.full && sim.full_rejections() > full_base);
        let sync_fired = sim.faults_fired() > base && plan.is_some_and(|p| p.fails_sync());
        sim.clear_faults();
        // Slice 030: after a fault, the same boot may reopen; after a
        // failed sync, only a power loss may precede the reopen.
        if sync_fired {
            sim = power_loss(&sim, &mut rng);
            if rot.is_none() && cycle + 1 < CYCLES {
                rot = maybe_rot(&knobs, &sim, &mut rng);
            }
        } else if fired && !sim.is_powered_off() && rng.chance(1, 2) {
            // Slice 031 (`evict`): the same boot, after the kernel may have
            // evicted what a failed sync lost.
            evict_same_boot(&knobs, &sim, &mut rng);
        } else {
            sim = crash(&sim, &mut rng);
            if rot.is_none() && cycle + 1 < CYCLES {
                rot = maybe_rot(&knobs, &sim, &mut rng);
            }
        }
    }

    // A last recovery.
    let o = options(mode, cache);
    let Some(db) = open_store(
        &knobs,
        &mut sim,
        &mut rng,
        &o,
        rot.is_some(),
        &mut reserve_due,
        "final open",
    ) else {
        return (evicted, peak_tables);
    };
    if rot.is_some() {
        return (evicted, peak_tables);
    }
    if let Err(e) = equals(&db, &model) {
        let m = maybe.unwrap_or_else(|| panic!("final recovery differs from the model: {e}"));
        equals(&db, &m).unwrap_or_else(|e2| {
            panic!("final recovery is neither state: {e}; with the failed write: {e2}")
        });
    }
    db.close().unwrap();
    // A seed whose versions held more than `MAX_OPEN` tables must have
    // evicted: every table of a version was loaded, its file opened.
    assert!(
        peak_tables <= MAX_OPEN || evicted > 0,
        "the table cache never evicted in {CYCLES} cycles, with up to {peak_tables} tables \
         and max_open_files {MAX_OPEN}"
    );
    (evicted, peak_tables)
}

#[test]
fn crash_cycles_with_max_open_files_4() {
    // Per seed: (evicted, most tables held). A seed whose store never held
    // more than `MAX_OPEN` tables has nothing to evict (slice 029
    // maintainer ruling), so the fixture check is across seeds.
    let runs = Mutex::new(Vec::new());
    for_each_seed(
        "crash_cycles_with_max_open_files_4",
        "GLUON_CRASH_SEEDS",
        "GLUON_CRASH_SEED",
        20,
        |seed| {
            let r = crash_cycles(seed);
            runs.lock().unwrap().push(r);
        },
    );
    let runs = runs.into_inner().unwrap();
    eprintln!(
        "crash_cycles_with_max_open_files_4: {} seeds; opens over an injected StorageFull: \
         {} released RESERVE and reran (a), {} could not create RESERVE (b); \
         {} later opens recreated it; {} over a fault the CURRENT read-back consumed; \
         v1_tail_refusals: {}",
        runs.len(),
        RESERVE_RELEASED.load(Ordering::Relaxed),
        RESERVE_MISSING.load(Ordering::Relaxed),
        RESERVE_RECREATED.load(Ordering::Relaxed),
        READ_BACK.load(Ordering::Relaxed),
        audit_util::v1_tail_refusals()
    );
    // Slice 031 (review L5, M2): what the new knobs changed; no v1
    // tail refusal accepted with torn-sector and stale off.
    eprintln!(
        "table_cache_crash: knob firings: {}",
        audit_util::knob_firings()
    );
    audit_util::check_no_v1_tail_refusals(&audit_util::Knobs::from_env());
    let total: u64 = runs.iter().map(|r| r.0).sum();
    let over = runs.iter().filter(|r| r.1 > MAX_OPEN).count();
    // A single replayed seed may legitimately stay within the bound.
    assert!(
        total > 0 || over == 0 && runs.len() == 1,
        "fixture: the table cache never evicted across {} seeds ({over} held more than \
         {MAX_OPEN} tables)",
        runs.len()
    );
}
