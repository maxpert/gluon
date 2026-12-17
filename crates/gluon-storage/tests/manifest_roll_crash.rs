//! Slice 036 (`the design notes`, DUR-3): crashes
//! and failures at every step of a manifest roll. Acceptance 4 and 5, and
//! the stale old manifest of "Failures".
//!
//! The steps are found by `TapFs` (`tests/manifest_roll_util`) from the
//! files and operations the format fixes, with no engine hook: the new
//! `MANIFEST-*`'s create, write, sync and the directory sync after it;
//! `CURRENT.tmp`'s create, write and sync; the rename over `CURRENT` and the
//! directory sync after it; the old manifest's removal, and a directory
//! sync right after it if the roll makes one (optional). At each step
//! `TapFs` cuts power as the operation runs (`During`) or right after it
//! (`After`), or fails that operation alone (`SimFs::fail_next`).
//!
//! The store runs `Background::Inline`, so a roll's steps are the only
//! operations between them, with `max_manifest_bytes` = 64 KiB and keys up
//! to 1 KiB, so a roll comes every few dozen flushes. Every write is synced:
//! the model of the data is exact after any crash. A roll is triggered by
//! a flush's edit or a compaction's (one that removes tables); both are
//! targeted.
//!
//! The oracle. The edit that triggers a roll is synced before the roll
//! starts, so the last acknowledged version is the one `TapFs` replays from
//! the acknowledged records when the target fires. After the crash:
//! - `manifest::recover` of the image gives that version (tables, levels,
//!   metadata, `log_number`, `last_seq`; `next_file` at least as high);
//! - `CURRENT` names the old manifest or the new one, and the new one
//!   holds the snapshot alone (or with a carried proof, see
//!   `check_rolled_records`);
//! - the reopen succeeds and holds the model; one `MANIFEST-*` is left and
//!   `CURRENT` names it; the table files are the version's; anything moved
//!   to `lost/` is a table an acknowledged edit removed, and nothing at all
//!   after a roll a flush triggered.
//!
//! Failures (acceptance 5): the call that hit the failure returns an error,
//! the store is poisoned (writes, flushes and compactions return
//! `Poisoned`), reads still serve the model, `close` fails, and the next
//! open recovers the last acknowledged version, as above. After a failed
//! sync the store is reopened only after a power loss (the slice 030
//! ruling in `tests/audit_util`); after any other failure also in the same
//! boot and after a process crash.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (defaults per test below), `GLUON_CRASH_SEED=n`
//! replays one. A failure names its seed and the target.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`; the suites
//! have no `GLUON_CRASH_KNOBS`): every `SimFs` gets the model knobs asked
//! for (`tears`, `reorder`, `stale`, `evict`, `torn-sector`), and with
//! `open-cut` each reopen is first cut at random points
//! (`audit_util::cut_opens`). `evict` fires only where a failed sync lost
//! writes, that is in the failure test's process images. Not honoured:
//! `faults` (the failure test injects one fault at every roll step
//! instead of a random one), `rot` (bit flips of the manifest are
//! `manifest_crash`'s criterion 5) and `full` (no `NoSpace` contract of the
//! roll's own; a full disk poisons it as any failed write does).

mod audit_util;
mod bg_util;
mod manifest_roll_util;
mod rdel_e2e_util;

use std::env;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::manifest;
use gluon_storage::{Db, Error, Options};

use audit_util::{Knobs, cut_opens, knob_firings, panic_text};
use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_table};
use manifest_roll_util::{
    ALL_STEPS, Action, CURRENT_TMP, Class, DIR, ENDS, End, Fired, Step, TapFs, Target, Until, Ver,
    When, Work, big_universe, check_data, check_rolled_records, crash_image, current_manifest,
    manifest_name, one_manifest, open_plain, open_tap, parse_table_name, roll_opts, run_until,
    table_numbers,
};

/// Rounds a run may take to reach its target roll.
const MAX_ROUNDS: u64 = 1500;
/// Crash cycles per seed in the multi-cycle test.
const CYCLES: u32 = 4;

// ---------------------------------------------------------------------------
// Seeds

fn seeds(default: u64) -> Vec<u64> {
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
        .unwrap_or(default);
    (0..n).collect()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
fn for_each_seed<T>(test: &str, default: u64, f: impl Fn(u64) -> T) -> Vec<T> {
    let mut out = Vec::new();
    for seed in seeds(default) {
        match catch_unwind(AssertUnwindSafe(|| f(seed))) {
            Ok(t) => out.push(t),
            Err(p) => panic!(
                "{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    out
}

fn opts() -> Options {
    roll_opts(Background::Inline)
}

// ---------------------------------------------------------------------------
// The oracle

/// The crash image `img` recovers the version acknowledged when `f` fired,
/// from the old manifest or the new one.
fn check_image(img: &SimFs, f: &Fired, ctx: &str) {
    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let state = manifest::recover(&fs, Path::new(DIR))
        .unwrap_or_else(|e| panic!("{ctx}: recover of the crash image: {e}"));
    Ver::from_state(&state)
        .same_as(&f.acked)
        .unwrap_or_else(|e| panic!("{ctx}: the image is not the acknowledged version: {e}"));
    let (n, man) = current_manifest(img).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let named = Path::new(DIR).join(manifest_name(n));
    if named == f.new {
        check_rolled_records(&man)
            .unwrap_or_else(|e| panic!("{ctx}: the new manifest CURRENT names: {e}"));
    } else {
        assert_eq!(
            named, f.old,
            "{ctx}: CURRENT names neither the old manifest nor the new one"
        );
    }
}

/// Reopens the image (cut first, with `open-cut`) and checks it against
/// the model and the version acknowledged when `f` fired. Returns the open
/// store, its `TapFs` and the file system it runs on.
fn reopen_and_check(
    img: SimFs,
    model: &manifest_roll_util::Model,
    f: &Fired,
    knobs: &Knobs,
    rng: &mut SimRng,
    ctx: &str,
) -> (TapFs, Db, SimFs) {
    let o = opts();
    let mut img = img;
    let cuts = cut_opens(knobs, &mut img, rng, |fs| open_plain(fs, &o));
    let ctx = format!("{ctx}, {cuts} cut opens");
    let (tap, db) = open_tap(&img, &o).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    check_data(&db, model).unwrap_or_else(|e| panic!("{ctx}: reopened data: {e}"));
    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let v = Ver::from_state(
        &manifest::recover(&fs, Path::new(DIR))
            .unwrap_or_else(|e| panic!("{ctx}: recover after the reopen: {e}")),
    );
    assert_eq!(
        v.tables, f.acked.tables,
        "{ctx}: the reopened version's tables are not the acknowledged ones"
    );
    one_manifest(&img).unwrap_or_else(|e| panic!("{ctx}: after the reopen: {e}"));
    assert!(
        !img.exists(&Path::new(DIR).join(CURRENT_TMP)),
        "{ctx}: CURRENT.tmp left after the reopen"
    );
    assert_eq!(
        table_numbers(&img),
        v.numbers(),
        "{ctx}: the table files are not the version's"
    );
    let lost: Vec<String> = db.lost_files();
    for name in &lost {
        // `{n:016x}.gtb`, or with `.{k}` added when lost/ held the name.
        let t = name.get(..20).and_then(parse_table_name);
        assert!(
            t.is_some_and(|n| f.acked.removed.contains(&n)),
            "{ctx}: the reopen moved {name} to lost/, which no acknowledged edit removed"
        );
    }
    if f.class == Class::Flush {
        assert!(
            lost.is_empty(),
            "{ctx}: the reopen moved {lost:?} to lost/ after a roll a flush triggered"
        );
    }
    tap.assert_clean(&format!("{ctx}: the reopen"));
    (tap, db, img)
}

// ---------------------------------------------------------------------------
// Step coverage

/// Every roll runs the slice's steps in order (each durable before the
/// next: the new manifest written, synced and its entry synced before
/// `CURRENT.tmp`; the rename synced before the old manifest goes), for a
/// flush-triggered and a compaction-triggered roll; `TapFs` finds nothing
/// wrong on the way.
#[test]
fn roll_runs_every_step_in_order() {
    let o = opts();
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let mut work = Work::new(big_universe(0), true);
    let mut rng = SimRng::new(0);
    let classes = |tap: &TapFs, c: Class| tap.rolls().iter().filter(|r| r.class == c).count();
    while classes(&tap, Class::Flush) < 2 || classes(&tap, Class::Compaction) < 1 {
        work.round(&db, &mut rng).unwrap();
        assert!(
            work.rounds < MAX_ROUNDS,
            "no flush- and compaction-triggered rolls within {MAX_ROUNDS} rounds: {} rolls, \
             the current manifest is {:?} B; violations: {:?}",
            tap.rolls().len(),
            tap.current_len(),
            tap.violations()
        );
    }
    for (i, r) in tap.rolls().iter().enumerate() {
        if r.done() {
            r.check_order()
                .unwrap_or_else(|e| panic!("roll {i} ({:?}): {e}", r.class));
        }
    }
    db.close().unwrap();
    tap.assert_clean("after the run");
    one_manifest(&sim).unwrap();
}

// ---------------------------------------------------------------------------
// Acceptance 4: a crash at each step

#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    trials: u64,
    missed_optional: u64,
}

/// One crash trial on a fresh store: runs the seed's workload until
/// `target` fires, crashes with `end`, and checks the image and the reopen.
fn crash_trial(seed: u64, knobs: &Knobs, target: Target, end: End, t: &mut Tally) {
    let ctx = format!(
        "seed {seed}, knobs {}, {:?} roll, {:?} {:?}, {end:?}",
        knobs.names(),
        target.class,
        target.step,
        target.action
    );
    let mut rng = SimRng::new(seed);
    let sim = knobs.sim();
    let o = opts();
    let (tap, db) = open_tap(&sim, &o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut work = Work::new(big_universe(seed), true);
    tap.arm(target);
    let f = match run_until(&db, &tap, &mut work, &mut rng, MAX_ROUNDS, &ctx) {
        Until::Missed(steps) => {
            assert!(
                !target.step.required(),
                "{ctx}: the roll never ran {:?}: {steps:?}",
                target.step
            );
            t.missed_optional += 1;
            return;
        }
        Until::Fired(f, _) => f,
    };
    tap.assert_clean(&format!("{ctx}: before the crash"));
    t.trials += 1;
    drop(db);
    let img = crash_image(&sim, end, &mut rng);
    check_image(&img, &f, &ctx);
    let (_tap, db, _img) = reopen_and_check(img, &work.model, &f, knobs, &mut rng, &ctx);
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the reopen: {e}"));
}

/// Acceptance 4: a power cut during and right after every step of a roll,
/// for a roll a flush triggered and one a compaction triggered, each
/// followed by a power loss, a process crash, or a process crash then a
/// power loss (rotating with the seed, so 3 seeds cover every combination).
/// Default 6 seeds.
#[test]
fn crash_at_every_roll_step() {
    let knobs = Knobs::from_env();
    let tallies = for_each_seed("crash_at_every_roll_step", 6, |seed| {
        let mut t = Tally::default();
        let mut i = seed as usize;
        for class in [Class::Flush, Class::Compaction] {
            for step in ALL_STEPS {
                for when in [When::During, When::After] {
                    let target = Target {
                        class: Some(class),
                        step,
                        action: Action::Cut(when),
                    };
                    crash_trial(seed, &knobs, target, ENDS[i % ENDS.len()], &mut t);
                    i += 1;
                }
            }
        }
        t
    });
    let trials: u64 = tallies.iter().map(|t| t.trials).sum();
    let missed: u64 = tallies.iter().map(|t| t.missed_optional).sum();
    eprintln!(
        "crash_at_every_roll_step: {} seeds, {trials} crashes, {missed} optional steps never \
         run; knobs {}; knob firings: {}",
        tallies.len(),
        knobs.names(),
        knob_firings()
    );
}

/// Acceptance 4, several crash and recover cycles: per seed, 4 cycles on
/// one store, each crashing at a random step of a random roll (any, a
/// flush's or a compaction's) with a random end, then reopening and going
/// on from the recovered store. Default 20 seeds.
#[test]
fn crash_cycles_at_random_roll_steps() {
    let knobs = Knobs::from_env();
    let crashes = for_each_seed("crash_cycles_at_random_roll_steps", 20, |seed| {
        let mut rng = SimRng::new(seed ^ 0x0036_c0c0);
        let o = opts();
        let mut sim = knobs.sim();
        let mut work = Work::new(big_universe(seed), true);
        let (mut tap, mut db) = open_tap(&sim, &o).unwrap();
        let mut crashes = 0;
        for cycle in 0..CYCLES {
            let class = [None, Some(Class::Flush), Some(Class::Compaction)][rng.below(3) as usize];
            let step = ALL_STEPS[rng.below(ALL_STEPS.len() as u64) as usize];
            let when = if rng.chance(1, 2) {
                When::During
            } else {
                When::After
            };
            let end = ENDS[rng.below(3) as usize];
            let ctx = format!(
                "seed {seed}, knobs {}, cycle {cycle}, {class:?} roll, {step:?} {when:?}, {end:?}",
                knobs.names()
            );
            tap.arm(Target {
                class,
                step,
                action: Action::Cut(when),
            });
            match run_until(&db, &tap, &mut work, &mut rng, MAX_ROUNDS, &ctx) {
                Until::Missed(steps) => {
                    assert!(
                        !step.required(),
                        "{ctx}: the roll never ran {step:?}: {steps:?}"
                    );
                }
                Until::Fired(f, _) => {
                    tap.assert_clean(&format!("{ctx}: before the crash"));
                    drop(db);
                    let img = crash_image(&sim, end, &mut rng);
                    check_image(&img, &f, &ctx);
                    let (t2, d2, s2) =
                        reopen_and_check(img, &work.model, &f, &knobs, &mut rng, &ctx);
                    tap = t2;
                    db = d2;
                    sim = s2;
                    crashes += 1;
                }
            }
        }
        db.close().unwrap();
        tap.assert_clean(&format!("seed {seed}: the last run"));
        // What the cycles left is durable: a power loss of the closed store
        // reopens to the model.
        let img = crash_image(&sim, End::PowerLoss, &mut rng);
        let db = open_plain(&img, &o).unwrap_or_else(|e| panic!("seed {seed}: final open: {e}"));
        check_data(&db, &work.model).unwrap_or_else(|e| panic!("seed {seed}: final data: {e}"));
        db.close().unwrap();
        crashes
    });
    eprintln!(
        "crash_cycles_at_random_roll_steps: {} seeds, {} crashes; knobs {}; knob firings: {}",
        crashes.len(),
        crashes.iter().sum::<u32>(),
        knobs.names(),
        knob_firings()
    );
}

// ---------------------------------------------------------------------------
// Acceptance 5: a failure at each step poisons

/// How the store is reopened after a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum After {
    SameBoot,
    Crash(End),
}

/// One failure trial: the operation of `step` fails (EIO) in the first roll
/// of `class`; the store must poison, keep serving reads, and the next open
/// (by `after`) recover the last acknowledged version.
fn poison_trial(seed: u64, knobs: &Knobs, class: Class, step: Step, after: After, t: &mut Tally) {
    let ctx = format!(
        "seed {seed}, knobs {}, {class:?} roll, {step:?} fails, then {after:?}",
        knobs.names()
    );
    let mut rng = SimRng::new(seed);
    let sim = knobs.sim();
    let o = opts();
    let (tap, db) = open_tap(&sim, &o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut work = Work::new(big_universe(seed), true);
    tap.arm(Target {
        class: Some(class),
        step,
        action: Action::Fail(io::ErrorKind::Other),
    });
    let (f, r) = match run_until(&db, &tap, &mut work, &mut rng, MAX_ROUNDS, &ctx) {
        Until::Missed(steps) => {
            assert!(
                !step.required(),
                "{ctx}: the roll never ran {step:?}: {steps:?}"
            );
            t.missed_optional += 1;
            return;
        }
        Until::Fired(f, r) => (f, r),
    };
    t.trials += 1;
    assert!(
        sim.faults_fired() >= 1,
        "{ctx}: fixture: the fault never fired"
    );
    assert!(r.is_err(), "{ctx}: the call whose roll failed returned Ok");
    assert!(
        matches!(db.put(b"after", b"poison"), Err(Error::Poisoned)),
        "{ctx}: a write after the failed roll is not Poisoned"
    );
    assert!(
        matches!(db.flush(), Err(Error::Poisoned)),
        "{ctx}: a flush after the failed roll is not Poisoned"
    );
    assert!(
        matches!(db.compact(), Err(Error::Poisoned)),
        "{ctx}: a compaction after the failed roll is not Poisoned"
    );
    check_data(&db, &work.model).unwrap_or_else(|e| panic!("{ctx}: reads after the poison: {e}"));
    assert!(
        db.close().is_err(),
        "{ctx}: close of a poisoned store returned Ok"
    );
    tap.assert_clean(&format!("{ctx}: before the reopen"));
    let img = match after {
        After::SameBoot => {
            sim.clear_faults();
            sim.clone()
        }
        After::Crash(end) => crash_image(&sim, end, &mut rng),
    };
    check_image(&img, &f, &ctx);
    let (_tap, db, _img) = reopen_and_check(img, &work.model, &f, knobs, &mut rng, &ctx);
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the reopen: {e}"));
}

/// Acceptance 5: an injected failure of the operation of every roll step
/// (create, write, sync and directory sync of the new manifest; create,
/// write and sync of `CURRENT.tmp`; the rename; the directory sync after
/// it; the old manifest's removal; the optional last directory sync), for
/// a flush's roll and a compaction's, poisons the store, and the next open
/// recovers the last acknowledged version: in the same boot or after a
/// process crash (not after a failed sync), or after a power loss, rotating
/// with the seed. Default 8 seeds.
#[test]
fn failure_at_every_roll_step_poisons() {
    let knobs = Knobs::from_env();
    let tallies = for_each_seed("failure_at_every_roll_step_poisons", 8, |seed| {
        let mut t = Tally::default();
        let mut i = seed as usize;
        for class in [Class::Flush, Class::Compaction] {
            for step in ALL_STEPS {
                let afters: &[After] = if step.is_sync() {
                    &[
                        After::Crash(End::PowerLoss),
                        After::Crash(End::ProcessThenPowerLoss),
                    ]
                } else {
                    &[
                        After::SameBoot,
                        After::Crash(End::PowerLoss),
                        After::Crash(End::Process),
                        After::Crash(End::ProcessThenPowerLoss),
                    ]
                };
                poison_trial(seed, &knobs, class, step, afters[i % afters.len()], &mut t);
                i += 1;
            }
        }
        t
    });
    eprintln!(
        "failure_at_every_roll_step_poisons: {} seeds, {} failures, {} optional steps never \
         run; knobs {}; knob firings: {}",
        tallies.len(),
        tallies.iter().map(|t| t.trials).sum::<u64>(),
        tallies.iter().map(|t| t.missed_optional).sum::<u64>(),
        knobs.names(),
        knob_firings()
    );
}

// ---------------------------------------------------------------------------
// The stale old manifest

/// A crash after the switch is durable but before the old manifest is
/// removed leaves it behind, unnamed by `CURRENT`. Here it is overwritten
/// with garbage, so reading it would fail. A read-only open neither reads
/// it nor fails, and leaves it; a read-write open neither reads it nor
/// fails, and deletes it, as open step 9 does today with every
/// `MANIFEST-*` other than its own (not reported, not moved to `lost/`).
#[test]
fn stale_old_manifest_is_neither_read_nor_fatal() {
    let o = opts();
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let mut work = Work::new(big_universe(11), true);
    let mut rng = SimRng::new(11);
    tap.arm(Target {
        class: None,
        step: Step::RenameSyncDir,
        action: Action::Cut(When::After),
    });
    let f = match run_until(&db, &tap, &mut work, &mut rng, MAX_ROUNDS, "stale") {
        Until::Fired(f, _) => f,
        Until::Missed(steps) => panic!("the roll never synced its rename: {steps:?}"),
    };
    drop(db);
    let img = crash_image(&sim, End::PowerLoss, &mut rng);
    assert!(img.exists(&f.old), "fixture: the old manifest is gone");
    let (n, _) = current_manifest(&img).unwrap();
    assert_eq!(
        Path::new(DIR).join(manifest_name(n)),
        f.new,
        "fixture: the rename was synced"
    );
    // Garbage in place of the stale manifest, durably.
    img.remove(&f.old).unwrap();
    img.sync_dir(Path::new(DIR)).unwrap();
    let mut w = img.create(&f.old).unwrap();
    w.append(&[0xA5; 300]).unwrap();
    w.sync().unwrap();
    drop(w);
    img.sync_dir(Path::new(DIR)).unwrap();
    let stale = f.old.clone();
    let reads_of_stale = |t: &TapFs| t.bytes_read(|p| p == stale);

    let mut ro = o.clone();
    ro.read_only = true;
    let reader = TapFs::over(&img, Path::new(DIR), ro.max_manifest_bytes);
    let db = Db::open(reader.fs(), Path::new(DIR), ro).expect("read-only open");
    check_data(&db, &work.model).unwrap();
    drop(db);
    assert_eq!(
        reads_of_stale(&reader),
        0,
        "the read-only open read the stale manifest"
    );
    assert!(
        img.exists(&f.old),
        "the read-only open removed the stale manifest"
    );

    let tap = TapFs::over(&img, Path::new(DIR), o.max_manifest_bytes);
    let db = Db::open(tap.fs(), Path::new(DIR), o).expect("read-write open");
    check_data(&db, &work.model).unwrap();
    assert_eq!(reads_of_stale(&tap), 0, "the open read the stale manifest");
    assert!(!img.exists(&f.old), "the open kept the stale manifest");
    let old_name = f.old.file_name().unwrap().to_str().unwrap().to_owned();
    assert!(
        !db.lost_files().iter().any(|n| n.starts_with(&old_name)),
        "the stale manifest went to lost/"
    );
    one_manifest(&img).unwrap();
    db.close().unwrap();
    assert!(!img.exists(&Path::new(DIR).join(CURRENT_TMP)));
}

// ---------------------------------------------------------------------------
// Review round 1, ruling 2: the `tables_deleted` window

/// A hang guard only: the passing case waits on a gate, never on time.
const HANG: Duration = Duration::from_secs(30);

/// One trial of [`roll_while_inputs_are_removed_keeps_their_proof`].
fn tables_deleted_window_trial(seed: u64, knobs: &Knobs, end: End) {
    let ctx = format!("seed {seed}, knobs {}, {end:?}", knobs.names());
    let mut rng = SimRng::new(seed ^ 0x0036_de1e);
    let mut o = roll_opts(Background::Threads);
    // Only the test's `compact` compacts, and no write stalls.
    o.l0_compaction_trigger = 500;
    o.l0_stop_trigger = 1000;
    let sim = knobs.sim();
    let tap = TapFs::over(&sim, Path::new(DIR), o.max_manifest_bytes);
    let hook = HookFs::new(tap.fs());
    let db = Arc::new(
        Db::open(hook.clone(), Path::new(DIR), o.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}")),
    );
    tap.set_runtime(true);
    let gate = Gate::new();
    // Declared after the `Db`: a failing assertion opens the gate first.
    let _open = OpenOnDrop(Arc::clone(&gate));
    let mut model = manifest_roll_util::Model::new();
    let mut put_flush = |db: &Db, k: Vec<u8>, rng: &mut SimRng| {
        let v: Vec<u8> = (0..1 + rng.below(32))
            .map(|_| rng.next_u64() as u8)
            .collect();
        db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        model.insert(k, v);
    };

    // Two L0 tables: the compaction's inputs.
    for i in 0..2u32 {
        put_flush(&db, format!("input{i}").into_bytes(), &mut rng);
    }
    let inputs = table_numbers(&sim);
    assert_eq!(inputs.len(), 2, "{ctx}: fixture: two L0 tables");

    // Hold the compaction at the removal of its first input: its edit is
    // synced and installed, no input is removed yet, and the removals'
    // directory sync has not run.
    let g = Arc::clone(&gate);
    hook.set_hook(move |ev| {
        if let Ev::Remove(p) = ev
            && is_table(p)
        {
            g.pass();
        }
        Ok(())
    });
    let compactor = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.compact())
    };
    assert!(
        gate.wait_waiters(1, HANG),
        "{ctx}: fixture: the compaction never reached the removal of an input"
    );
    let removed = tap.acked().map(|v| v.removed).unwrap_or_default();
    assert!(
        inputs.iter().all(|n| removed.contains(n)),
        "{ctx}: fixture: the held compaction's edit does not remove {inputs:?} \
         (acknowledged removals {removed:?})"
    );

    // In that window, flushes until one rolls the manifest. Large keys make
    // large edits, so the 64 KiB manifest rolls within a few dozen.
    let rolls_before = tap.rolls().len();
    let mut i = 0u32;
    while tap.rolls().len() == rolls_before {
        let mut k = format!("window{i:04}-").into_bytes();
        k.resize(1000, b'w');
        put_flush(&db, k, &mut rng);
        i += 1;
        assert!(
            i < 300,
            "{ctx}: fixture: no roll within 300 flushes in the window (the manifest is {:?} B)",
            tap.current_len()
        );
    }
    let roll = tap.rolls().last().cloned().unwrap();
    assert!(
        roll.done(),
        "{ctx}: fixture: the roll did not finish: {roll:?}"
    );
    assert_eq!(
        gate.waiting(),
        1,
        "{ctx}: fixture: the compaction left the window"
    );
    for n in &inputs {
        assert!(
            sim.exists(&Path::new(DIR).join(format!("{n:016x}.gtb"))),
            "{ctx}: fixture: input {n} is gone before its removal"
        );
    }
    tap.assert_clean(&format!("{ctx}: before the crash"));
    let acked = tap
        .acked()
        .unwrap_or_else(|| panic!("{ctx}: no acknowledged version"));

    // Power is cut before the removals and their directory sync; the held
    // compaction then fails.
    sim.cut_power();
    gate.open();
    let _ = compactor.join().expect("the compactor panicked");
    drop(db);
    let img = crash_image(&sim, end, &mut rng);

    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let state = manifest::recover(&fs, Path::new(DIR))
        .unwrap_or_else(|e| panic!("{ctx}: recover of the crash image: {e}"));
    Ver::from_state(&state)
        .same_as(&acked)
        .unwrap_or_else(|e| panic!("{ctx}: the image is not the acknowledged version: {e}"));
    let (n, _) = current_manifest(&img).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    assert_eq!(
        Path::new(DIR).join(manifest_name(n)),
        roll.new,
        "{ctx}: fixture: CURRENT does not name the manifest the window's roll installed"
    );

    let db = open_plain(&img, &o).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    assert!(
        db.lost_files().is_empty(),
        "{ctx}: the reopen moved {:?} to lost/ (the compaction's inputs are {inputs:?}): the \
         roll in the window between the compaction's edit and its inputs' durable removal \
         dropped their proof",
        db.lost_files()
    );
    check_data(&db, &model).unwrap_or_else(|e| panic!("{ctx}: reopened data: {e}"));
    let v = Ver::from_state(
        &manifest::recover(&fs, Path::new(DIR))
            .unwrap_or_else(|e| panic!("{ctx}: recover after the reopen: {e}")),
    );
    assert_eq!(
        v.tables, acked.tables,
        "{ctx}: the reopened version's tables are not the acknowledged ones"
    );
    assert_eq!(
        table_numbers(&img),
        v.numbers(),
        "{ctx}: the table files are not the version's"
    );
    one_manifest(&img).unwrap_or_else(|e| panic!("{ctx}: after the reopen: {e}"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the reopen: {e}"));
}

/// Review round 1, ruling 2: a roll that lands after a compaction's edit
/// but before its inputs' removal is durable keeps their proof, so
/// `tables_deleted` must come only after the removals and their
/// `sync_dir`.
///
/// `Threads`. A `HookFs` gate holds the compaction at the removal of its
/// first input (no sleep); in that window flushes run until one rolls the
/// manifest, and power is cut before any input is removed. The reopen then
/// finds the inputs on disk and must know them dead from the rolled
/// manifest's carry: it deletes them, moves nothing to `lost/`, and its
/// version is the acknowledged one. If the proof were dropped before the
/// removals (the reviewer's mutant M9), the roll would carry nothing and
/// the inputs would go to `lost/`.
///
/// Ends rotate with the seed (power loss, process crash, process crash then
/// power loss). Default 6 seeds.
#[test]
fn roll_while_inputs_are_removed_keeps_their_proof() {
    let knobs = Knobs::from_env();
    for_each_seed(
        "roll_while_inputs_are_removed_keeps_their_proof",
        6,
        |seed| {
            tables_deleted_window_trial(seed, &knobs, ENDS[seed as usize % ENDS.len()]);
        },
    );
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `manifest_roll_crash`: a roll whose snapshot and carry records hold engine-made tag 8 tables.
#[test]
fn range_deletes_roll_with_tag8_tables() {
    rdel_e2e_util::crash_cases::roll_with_tag8_tables();
}

// ---------------------------------------------------------------------------
// Slice 049e §5.7: compaction GC (new functions only; the cases live in
// `rdel_gc_util/crash_cases.rs`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

#[path = "rdel_gc_util/crash_cases.rs"]
mod rdel_gc_crash;

/// Slice 049e §5.7 `manifest_roll_crash`: rolls while a job whose outputs are all empty waits to delete its inputs.
#[test]
fn range_deletes_gc_roll_while_gc_job_waits() {
    rdel_gc_crash::roll_while_gc_job_waits();
}
