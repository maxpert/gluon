//! Slice 036 (`the design notes`, DUR-3): the
//! manifest rolls while the store is open. Acceptance 1, 2, 3, 6 and the
//! speed report of 8; the crash and poison harness (4, 5) is
//! `manifest_roll_crash.rs`.
//!
//! Every store here runs over `TapFs` (`tests/manifest_roll_util`), which
//! checks on every manifest operation that:
//! - each edit leaves the manifest within `max(max_manifest_bytes, 2 × S) +
//!   E` (S: the manifest file's length right after its creation, that is
//!   its header, snapshot and carry record if any, per the slice's "Rulings
//!   on review round 1", 1; E: the edit), and a roll starts only from a
//!   manifest at least `max(max_manifest_bytes, 2 × S)` long;
//! - at most two `MANIFEST-*` files exist when a roll creates one;
//! - an edit goes only to the manifest `CURRENT` names, and each rolled
//!   snapshot equals the version the acknowledged records build (no edit
//!   lost between the snapshot and the switch), in the pinned order.
//!
//! The roll rule as read here: roll after an append leaves the manifest
//! above `max_manifest_bytes` and above twice its **own** `S` (the bytes
//! written when that file was created: header, record 0 and the carry
//! record), not twice a snapshot of the live version.
//!
//! Before slice 036 nothing rolls: the bound fails at the first edit past
//! 64 KiB, and every test that waits for a roll reports that none came.
//!
//! Sizes: `GLUON_ROLL_FLUSHES` overrides the 2,000 rounds (one flush each)
//! of the size tests.

mod bg_util;
mod manifest_roll_util;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::manifest::{self, ManifestWriter, TableMeta, VersionEdit};
use gluon_storage::{Db, Error, Options};

use bg_util::{l0, wait_until};
use manifest_roll_util::{
    DIR, MIN_MAX_MANIFEST_BYTES, Model, TapFs, Ver, Work, big_universe, check_data,
    current_manifest, one_manifest, open_plain, open_tap, roll_opts, small_universe, table_numbers,
};

const HANG: Duration = Duration::from_secs(30);

fn rounds() -> u64 {
    env::var("GLUON_ROLL_FLUSHES")
        .ok()
        .map(|s| s.trim().parse().expect("GLUON_ROLL_FLUSHES must be a u64"))
        .unwrap_or(2000)
}

fn fresh_store(o: &Options) -> SimFs {
    let sim = SimFs::new();
    drop(open_plain(&sim, o).expect("create the store"));
    sim
}

/// After a clean close: the version the manifest recovers is the one the
/// acknowledged records build, the reopened store holds `m`, the table
/// files are exactly the version's, nothing went to `lost/`, and one
/// manifest is left.
fn reopen_matches(sim: &SimFs, tap: &TapFs, m: &Model, o: &Options, ctx: &str) {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let acked = tap
        .acked()
        .unwrap_or_else(|| panic!("{ctx}: no acknowledged version"));
    let recovered = manifest::recover(&fs, Path::new(DIR))
        .unwrap_or_else(|e| panic!("{ctx}: recover before the reopen: {e}"));
    Ver::from_state(&recovered)
        .same_as(&acked)
        .unwrap_or_else(|e| panic!("{ctx}: an acknowledged edit is missing: {e}"));
    let db = open_plain(sim, o).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    check_data(&db, m).unwrap_or_else(|e| panic!("{ctx}: reopened data: {e}"));
    assert!(
        db.lost_files().is_empty(),
        "{ctx}: the reopen moved unreferenced files to lost/: {:?}",
        db.lost_files()
    );
    let version = Ver::from_state(&manifest::recover(&fs, Path::new(DIR)).unwrap());
    assert_eq!(
        table_numbers(sim),
        version.numbers(),
        "{ctx}: the table files are not the version's"
    );
    one_manifest(sim).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Acceptance 6: validation

/// `max_manifest_bytes` below 64 KiB is `InvalidArgument` at open, for a new
/// store, an existing one, and a read-only open; 64 KiB and `u64::MAX` open.
#[test]
fn max_manifest_bytes_below_64_kib_is_invalid_argument() {
    let o = roll_opts(Background::Inline);
    for bad in [0, 1, 4096, MIN_MAX_MANIFEST_BYTES - 1] {
        let mut b = o.clone();
        b.max_manifest_bytes = bad;
        let sim = SimFs::new();
        let r = open_plain(&sim, &b);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "new store, max_manifest_bytes {bad}: {:?}",
            r.map(|_| ())
        );
        let sim = fresh_store(&o);
        let r = open_plain(&sim, &b);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "existing store, max_manifest_bytes {bad}: {:?}",
            r.map(|_| ())
        );
        let mut ro = b.clone();
        ro.read_only = true;
        let r = open_plain(&sim, &ro);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "read-only open, max_manifest_bytes {bad}: {:?}",
            r.map(|_| ())
        );
    }
    for good in [MIN_MAX_MANIFEST_BYTES, MIN_MAX_MANIFEST_BYTES + 1, u64::MAX] {
        let mut g = o.clone();
        g.max_manifest_bytes = good;
        let sim = SimFs::new();
        let db = open_plain(&sim, &g)
            .unwrap_or_else(|e| panic!("max_manifest_bytes {good} must open: {e}"));
        db.close().unwrap();
    }
}

/// A read-only open of a store whose manifest is over the bound opens and
/// writes nothing (no roll); a read-write open of it then succeeds.
#[test]
fn read_only_open_over_the_bound_does_not_roll() {
    // A store that never rolls (bound u64::MAX) grows its manifest past
    // 64 KiB; the Db is dropped without a reopen, so the big manifest stays.
    let mut grow = roll_opts(Background::Inline);
    grow.max_manifest_bytes = u64::MAX;
    let sim = SimFs::new();
    let db = open_plain(&sim, &grow).unwrap();
    let mut work = Work::new(big_universe(7), true);
    let mut rng = SimRng::new(7);
    while current_manifest(&sim).unwrap().1.len < 3 * MIN_MAX_MANIFEST_BYTES as usize {
        work.round(&db, &mut rng).unwrap();
        assert!(work.rounds < 5000, "fixture: the manifest never grew");
    }
    drop(db);
    let before = tree(&sim);

    let mut ro = roll_opts(Background::Inline);
    ro.read_only = true;
    let tap = TapFs::over(&sim, Path::new(DIR), ro.max_manifest_bytes);
    let db = Db::open(tap.fs(), Path::new(DIR), ro).expect("read-only open over the bound");
    tap.set_runtime(true);
    check_data(&db, &work.model).unwrap();
    assert!(matches!(db.flush(), Err(Error::ReadOnly)));
    drop(db);
    assert!(tap.rolls().is_empty(), "a read-only open rolled");
    assert_eq!(tree(&sim), before, "a read-only open changed the store");

    // A read-write open with the 64 KiB bound installs a manifest within it.
    let o = roll_opts(Background::Inline);
    let db = open_plain(&sim, &o).unwrap();
    check_data(&db, &work.model).unwrap();
    let (_, img) = current_manifest(&sim).unwrap();
    assert!(
        img.len as u64 <= o.max_manifest_bytes.max(2 * img.created_bytes() as u64),
        "the open's manifest is {} B",
        img.len
    );
    db.close().unwrap();
}

fn tree(sim: &SimFs) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![PathBuf::from(DIR)];
    while let Some(d) = stack.pop() {
        for n in sim.list(&d).unwrap_or_default() {
            let p = d.join(n);
            match sim.read_all(&p) {
                Ok(b) => out.push((p, b)),
                Err(_) => stack.push(p),
            }
        }
    }
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// Acceptance 1: bounded size

/// Runs `n` rounds (write, flush, a compaction every 8) on a store with
/// the 64 KiB bound in `mode`; with `inline_checks`, checks after every
/// round that exactly one manifest exists and `CURRENT` names it.
fn churn(mode: Background, n: u64, seed: u64, inline_checks: bool) -> (SimFs, TapFs, Model) {
    let o = roll_opts(mode);
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let mut work = Work::new(small_universe(), false);
    let mut rng = SimRng::new(seed);
    for i in 0..n {
        work.round(&db, &mut rng)
            .unwrap_or_else(|e| panic!("{mode:?} round {i}: {e:?}"));
        if inline_checks {
            one_manifest(&sim).unwrap_or_else(|e| panic!("{mode:?} after round {i}: {e}"));
        }
        if i % 64 == 0 {
            tap.assert_clean(&format!("{mode:?} after round {i}"));
        }
    }
    db.close().unwrap();
    tap.assert_clean(&format!("{mode:?} after {n} rounds"));
    (sim, tap, work.model)
}

fn assert_rolled(tap: &TapFs, min: usize, ctx: &str) {
    let rolls = tap.rolls();
    assert!(
        rolls.len() >= min,
        "{ctx}: {} rolls over {} edits, want at least {min} (the current manifest is {:?} B)",
        rolls.len(),
        tap.edits(),
        tap.current_len()
    );
    assert!(
        tap.max_manifests() <= 2,
        "{ctx}: {} manifests at once",
        tap.max_manifests()
    );
}

/// Acceptance 1, `Inline`: thousands of flushes and compactions keep the
/// manifest within `max(64 KiB, 2 × S) + one edit` (S: header, snapshot and
/// carry), at most two
/// manifests exist and only during a roll (one after every call), every
/// roll runs the slice's steps in order, and the store reopens to its
/// model.
#[test]
fn bounded_manifest_inline() {
    let (sim, tap, model) = churn(Background::Inline, rounds(), 1, true);
    assert_rolled(&tap, 3, "Inline");
    for (i, r) in tap.rolls().iter().enumerate() {
        r.check_order()
            .unwrap_or_else(|e| panic!("Inline roll {i}: {e}"));
    }
    reopen_matches(&sim, &tap, &model, &roll_opts(Background::Inline), "Inline");
}

/// Acceptance 1, `Threads`: the same bound and count with the flush and
/// compaction workers.
#[test]
fn bounded_manifest_threads() {
    let (sim, tap, model) = churn(Background::Threads, rounds(), 2, false);
    assert_rolled(&tap, 3, "Threads");
    reopen_matches(
        &sim,
        &tap,
        &model,
        &roll_opts(Background::Threads),
        "Threads",
    );
}

// ---------------------------------------------------------------------------
// Acceptance 2: open cost

/// Acceptance 2: after a run that rolled, a reopen reads at most
/// `max(64 KiB, 2 × S) + one edit` bytes of manifest (S: header, snapshot
/// and carry) (counted by
/// `TapFs` on every `MANIFEST-*` read).
#[test]
fn reopen_reads_at_most_the_bound() {
    let (sim, tap, model) = churn(Background::Inline, rounds() / 2, 3, false);
    assert_rolled(&tap, 1, "the run");
    let (_, img) = current_manifest(&sim).unwrap();
    let edit = tap.max_edit().max(img.largest_edit()) as u64;
    let bound = MIN_MAX_MANIFEST_BYTES.max(2 * img.created_bytes() as u64) + edit;

    let o = roll_opts(Background::Inline);
    let reader = TapFs::over(&sim, Path::new(DIR), o.max_manifest_bytes);
    let db = Db::open(reader.fs(), Path::new(DIR), o).unwrap();
    let read = reader.bytes_read(manifest_roll_util::is_manifest);
    eprintln!(
        "reopen read {read} B of manifest (bound {bound}; the manifest was {} B)",
        img.len
    );
    assert!(
        read <= bound,
        "the reopen read {read} B of manifest, above the bound {bound}"
    );
    check_data(&db, &model).unwrap();
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Acceptance 3: no lost edit

/// Acceptance 3: with the `Threads` workers, a writer that flushes, and a
/// second thread that compacts at the same time, under rolls: every
/// acknowledged edit is in each rolled snapshot (`TapFs`) and in the
/// reopened version, the table files are the version's, and nothing is
/// kept unreferenced.
#[test]
fn no_lost_edit_with_concurrent_flushes_and_compactions() {
    let o = roll_opts(Background::Threads);
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let db = Arc::new(db);
    // The compactor compacts once per round the writer finished, while the
    // writer goes on with the next one.
    let (tx, rx) = mpsc::channel::<()>();
    let compactor = {
        let db = Arc::clone(&db);
        thread::spawn(move || {
            let mut n = 0u64;
            while rx.recv().is_ok() {
                db.compact().expect("concurrent compact");
                n += 1;
            }
            n
        })
    };
    let mut work = Work::new(small_universe(), false);
    work.compact_every = u64::MAX;
    let mut rng = SimRng::new(4);
    for i in 0..rounds() {
        work.round(&db, &mut rng)
            .unwrap_or_else(|e| panic!("round {i}: {e:?}"));
        tx.send(()).expect("the compactor is gone");
    }
    drop(tx);
    let compactions = compactor.join().expect("the compactor panicked");
    let db = Arc::try_unwrap(db).expect("one handle left");
    db.close().unwrap();
    eprintln!(
        "{} rounds, {compactions} concurrent compact calls, {} rolls",
        rounds(),
        tap.rolls().len()
    );
    tap.assert_clean("concurrent run");
    assert_rolled(&tap, 3, "concurrent run");
    reopen_matches(&sim, &tap, &work.model, &o, "concurrent run");
}

/// Acceptance 3 ("no unreferenced table is kept") when a roll lands while
/// a compaction's inputs await deletion: a pinned version holds an input,
/// so the compaction installs its edit and waits (slice 029); flushes then
/// roll the manifest, dropping the old manifest and the `RemoveTable` edit
/// in it; `close` ends the wait with the inputs on disk (slice 030, F9).
/// The next open must still know them dead: it deletes them and moves
/// nothing to `lost/`.
///
/// This needs the roll to keep the proof the old manifest held (for
/// example the carry record of `ManifestWriter::create_carrying`), which
/// the slice's "whose only record is a snapshot" does not say; see the
/// test report.
#[test]
fn roll_keeps_no_unreferenced_table_when_inputs_await_deletion() {
    let mut o = roll_opts(Background::Threads);
    o.l0_compaction_trigger = 2;
    // High enough that no write stalls while the compaction waits, low
    // enough that the background reserve fits the budget.
    o.l0_stop_trigger = 1000;
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let mut work = Work::new(big_universe(5), true);
    work.compact_every = u64::MAX;
    let mut rng = SimRng::new(5);
    work.round(&db, &mut rng).unwrap();
    let first = table_numbers(&sim);
    assert_eq!(first.len(), 1, "fixture: one table after round 0");
    let pin = db.pin_version();
    work.round(&db, &mut rng).unwrap();
    // The inputs: round 0's table and round 1's flush output (the lowest
    // new number: the compaction numbers its output after the flush).
    let flushed = *table_numbers(&sim)
        .difference(&first)
        .next()
        .expect("fixture: round 1 flushed a table");
    let inputs: Vec<u64> = first.iter().copied().chain([flushed]).collect();
    assert!(
        wait_until(HANG, || l0(&db.shape()) == 0),
        "fixture: the compaction never installed"
    );
    let rolls_before = tap.rolls().len();
    let mut n = 0;
    while tap.rolls().len() == rolls_before {
        work.round(&db, &mut rng).unwrap();
        n += 1;
        assert!(
            n < 400,
            "no roll within 400 flushes (the manifest is {:?} B)",
            tap.current_len()
        );
    }
    db.close().unwrap();
    drop(pin);
    tap.assert_clean("run");
    for t in &inputs {
        assert!(
            table_numbers(&sim).contains(t),
            "fixture: input {t} was deleted before the reopen"
        );
    }
    let db = open_plain(&sim, &o).unwrap();
    check_data(&db, &work.model).unwrap();
    assert!(
        db.lost_files().is_empty(),
        "the reopen kept dead compaction inputs in lost/: {:?} (inputs {inputs:?})",
        db.lost_files()
    );
    for t in &inputs {
        assert!(
            !table_numbers(&sim).contains(t),
            "input {t} is still in the store"
        );
    }
    db.close().unwrap();
}

/// Polls `cond`, yielding between tries (no sleep), until it holds. The
/// deadline is a hang guard only.
fn spin_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + HANG;
    while !cond() {
        assert!(Instant::now() < deadline, "{what}: not within {HANG:?}");
        thread::yield_now();
    }
}

/// A 1,000-byte key that ends in `i`: a table of one such key makes a
/// large `AddTable` (its smallest and largest keys are 1,000 bytes each).
fn big_key(i: u32) -> Vec<u8> {
    let mut k = vec![b'k'; 1000];
    k[996..].copy_from_slice(&i.to_be_bytes());
    k
}

/// Review round 1, ruling 1 (the reviewer's case, ported from their
/// scratch test): a carry record much larger than the snapshot must not
/// make every later edit roll.
///
/// `Threads`, `max_manifest_bytes` = 64 KiB. 80 puts of 1,000-byte keys,
/// each flushed; all 80 deleted and flushed; a pinned version, and a
/// compaction on a second thread whose 81 inputs then wait on the pin
/// (slice 029). Small flushes follow until the manifest rolls: the new
/// manifest carries the 81 inputs' proof (about 167 KB), with a snapshot
/// of one small table. `S` counts the carry (ruling 1), so the next roll
/// is due only past `2 × S`: the next 10 small flushes make at most one
/// roll, every roll starts from a due manifest, and every edit leaves its
/// manifest within `max(64 KiB, 2 × S) + one edit` (both checked by
/// `TapFs`). With `S` the snapshot alone, each of the 10 flushes rolls to
/// a new manifest of about 167 KB.
#[test]
fn large_carry_rolls_at_most_once_per_doubling() {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 512;
    o.table_bytes = 4096;
    // Only the test's `compact` compacts, and no write stalls.
    o.l0_compaction_trigger = 500;
    o.l0_stop_trigger = 1000;
    o.block_cache_bytes = 0;
    o.background = Background::Threads;
    o.reserve_bytes = Some(0);
    o.max_manifest_bytes = MIN_MAX_MANIFEST_BYTES;
    let sim = SimFs::new();
    let (tap, db) = open_tap(&sim, &o).unwrap();
    let db = Arc::new(db);
    let mut model = Model::new();
    let n = 80u32;
    for i in 0..n {
        db.put(&big_key(i), b"v").unwrap();
        db.flush().unwrap();
    }
    for i in 0..n {
        db.delete(&big_key(i)).unwrap();
    }
    db.flush().unwrap();
    let inputs = table_numbers(&sim);
    assert_eq!(inputs.len(), n as usize + 1, "fixture: one table per flush");
    let pin = db.pin_version();
    let compactor = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.compact())
    };
    spin_until("fixture: the compaction installs its edit", || {
        l0(&db.shape()) == 0
    });

    // Small flushes until the manifest rolls.
    let rolls_before = tap.rolls().len();
    let mut i = 0u32;
    while tap.rolls().len() == rolls_before {
        let k = format!("s{i:08}").into_bytes();
        db.put(&k, b"v").unwrap();
        model.insert(k, b"v".to_vec());
        db.flush().unwrap();
        i += 1;
        assert!(
            i < 20_000,
            "no roll within 20000 small flushes (the manifest is {:?} B); violations: {:?}",
            tap.current_len(),
            tap.violations()
        );
    }
    // The fixture: the rolled manifest carries the inputs' proof, and the
    // carry is larger than the snapshot.
    let (_, img) = current_manifest(&sim).unwrap();
    assert!(
        img.created_bytes() > 2 * img.snapshot_bytes(),
        "fixture: the rolled manifest's carry is not larger than its snapshot \
         ({} B created, {} B header and snapshot)",
        img.created_bytes(),
        img.snapshot_bytes()
    );
    let first_roll = tap.rolls().len();
    eprintln!(
        "first roll after {i} small flushes: S = {} B ({} B header and snapshot)",
        img.created_bytes(),
        img.snapshot_bytes()
    );

    // Ten more small flushes: far from doubling S, so at most one roll.
    let mut names = std::collections::BTreeSet::new();
    let mut max_len = 0;
    for j in 0..10u32 {
        let k = format!("t{j:08}").into_bytes();
        db.put(&k, b"v").unwrap();
        model.insert(k, b"v".to_vec());
        db.flush().unwrap();
        for name in manifest_roll_util::manifest_names(&sim) {
            let len = sim.read_all(&Path::new(DIR).join(&name)).unwrap().len();
            max_len = max_len.max(len);
            names.insert(name);
        }
    }
    let later = &tap.rolls()[first_roll..];
    assert!(
        later.len() <= 1,
        "{} rolls in 10 small flushes after a roll whose S is {} B: the carry must count in \
         S (rolls from (length, S): {:?}; {} manifests seen, the largest {max_len} B)",
        later.len(),
        img.created_bytes(),
        later
            .iter()
            .map(|r| (r.old_len, r.old_s))
            .collect::<Vec<_>>(),
        names.len()
    );
    tap.assert_clean("after the small flushes");

    drop(pin);
    compactor
        .join()
        .expect("the compactor panicked")
        .expect("the compaction");
    let db = Arc::try_unwrap(db).unwrap_or_else(|_| panic!("one handle left"));
    db.close().unwrap();
    tap.assert_clean("after the close");
    reopen_matches(&sim, &tap, &model, &o, "large carry");
}

// ---------------------------------------------------------------------------
// Acceptance 8: speed report

fn bench_dir(name: &str) -> PathBuf {
    let d = env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Acceptance 8 (a report, no bound), on `StdFs` under `GLUON_BENCH_DIR`:
///
/// - ns per roll at a version of about 1,000 tables: an `Inline` store
///   with compaction off flushes until it has rolled at 1,000 tables or
///   more; `TapFs` times each roll from the sync of the edit that triggered
///   it to the removal of the old manifest. Also `ManifestWriter::create`
///   of a 1,000-table snapshot alone (the install a roll reuses), median of
///   5.
/// - open time at a 64 MiB manifest against after a roll: a store's
///   manifest is replaced by one of the same version followed by about
///   64 MiB of edits (tables added and removed again), then opened (the
///   replay a 64 MiB bound allows, and what every open paid before this
///   slice once the manifest grew that far); the open installs a
///   snapshot-only manifest, and a second open measures that.
#[test]
#[ignore = "slice 036 speed report: run alone, in release"]
fn roll_speed_report() {
    if cfg!(debug_assertions) {
        panic!("run the speed report with --release");
    }
    let fs: Arc<dyn Fs> = Arc::new(StdFs);

    // ns per roll at about 1,000 tables, through the engine.
    let dir = bench_dir("gluon-roll-bench");
    let mut o = roll_opts(Background::Inline);
    o.l0_compaction_trigger = 5000;
    o.l0_stop_trigger = 5000;
    let tap = TapFs::over_fs(Arc::clone(&fs), &dir, o.max_manifest_bytes);
    tap.set_timing(true);
    let db = Db::open(tap.fs(), &dir, o.clone()).unwrap();
    tap.set_runtime(true);
    let mut i = 0u64;
    while !tap
        .rolls()
        .iter()
        .any(|r| r.tables >= 1000 && r.duration.is_some())
    {
        db.put(format!("k{i:07}").as_bytes(), b"v").unwrap();
        db.flush().unwrap();
        i += 1;
        assert!(i < 20_000, "no roll at 1,000 tables after {i} flushes");
    }
    db.close().unwrap();
    for r in tap.rolls() {
        eprintln!(
            "roll at {} tables: {} ns",
            r.tables,
            r.duration.map_or(0, |d| d.as_nanos())
        );
    }

    // ManifestWriter::create of a 1,000-table snapshot, alone.
    let state = manifest::recover(&fs, &dir).unwrap();
    assert!(state.levels.iter().map(Vec::len).sum::<usize>() >= 1000);
    let mut ns = Vec::new();
    for number in state.next_file + 1..state.next_file + 6 {
        let start = Instant::now();
        let w = ManifestWriter::create(&fs, &dir, number, &state).unwrap();
        ns.push(start.elapsed().as_nanos() as f64);
        drop(w);
    }
    eprintln!(
        "ManifestWriter::create of a {}-table snapshot: {:.0} ns (median of 5)",
        state.levels.iter().map(Vec::len).sum::<usize>(),
        median(ns)
    );
    let _ = std::fs::remove_dir_all(&dir);

    // Open time at a 64 MiB manifest, against after a roll.
    let dir = bench_dir("gluon-roll-open-bench");
    let o = roll_opts(Background::Inline);
    let db = Db::open(Arc::clone(&fs), &dir, o.clone()).unwrap();
    for i in 0..64u64 {
        db.put(format!("k{i:04}").as_bytes(), &[7u8; 64]).unwrap();
        if i % 8 == 7 {
            db.flush().unwrap();
        }
    }
    db.close().unwrap();
    let state = manifest::recover(&fs, &dir).unwrap();
    let m = state.next_file;
    let mut big = state.clone();
    big.next_file = m + 1;
    let mut w = ManifestWriter::create(&fs, &dir, m, &big).unwrap();
    let mut phantom = u64::MAX / 4;
    let mut len = 0u64;
    while len < 64 << 20 {
        let mut e = VersionEdit::new();
        for _ in 0..2000 {
            let meta = TableMeta {
                number: phantom,
                size: 4096,
                smallest: vec![b'a'; 100],
                largest: vec![b'z'; 100],
                min_seq: 1,
                max_seq: 1,
                entries: 1,
                nonce: phantom,
                store_uuid: state.identity.store_uuid,
                origin_shard: state.identity.origin_shard,
                rd: None,
            };
            e.add_table(1, meta).remove_table(1, phantom);
            phantom += 1;
        }
        w.append(&e).unwrap();
        len = std::fs::metadata(manifest::manifest_path(&dir, m))
            .unwrap()
            .len();
    }
    drop(w);
    let start = Instant::now();
    let db = Db::open(Arc::clone(&fs), &dir, o.clone()).unwrap();
    let before = start.elapsed();
    db.close().unwrap();
    let after_len = current_manifest_len(&dir);
    let start = Instant::now();
    let db = Db::open(Arc::clone(&fs), &dir, o).unwrap();
    let after = start.elapsed();
    db.close().unwrap();
    eprintln!(
        "open at a {len} B manifest: {} us; after the roll ({after_len} B): {} us",
        before.as_micros(),
        after.as_micros()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn current_manifest_len(dir: &Path) -> u64 {
    let names: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("MANIFEST-"))
        .collect();
    assert_eq!(names.len(), 1, "one manifest after an open");
    names[0].metadata().unwrap().len()
}
