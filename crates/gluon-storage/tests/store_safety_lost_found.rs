//! Slice 026, acceptance 2: no deletion on doubt (DUR-2, decision Q5).
//!
//! At open, an unreferenced table is deleted only when a `RemoveTable` edit
//! of the recovered manifest names it. Every other unreferenced table is
//! moved to `<dir>/lost+found/<name>`, byte-identical, and both directories
//! are synced before open returns. `Db::lost_found` reports what the open
//! moved. A table already in `lost+found` is never deleted or reopened.
//!
//! [`check_open`] (in `store_safety_util`) checks the whole rule after every
//! successful open in these tests, against the image the open started from:
//! the recovered version's tables, the `RemoveTable` names of the manifest's
//! accepted records, the table files present and `lost+found`'s content.
//!
//! The cases:
//!
//! - **Ruling 11.** A destroyed manifest tail (zeroed, overwritten with
//!   random bytes, truncated at or inside a record, or every frame of the
//!   last records zeroed) after synced `AddTable` edits reads as a torn
//!   tail. The tables only the destroyed edits named must end up in
//!   `lost+found`, and none may be deleted. Two shapes: a flush cut after
//!   its edit and before its WAL deletes (a real crash), and the seeded
//!   harness, whose session runs over [`KeepFs`]: removes of tables and WAL
//!   segments are skipped, as if every delete were deferred, so that any
//!   suffix of the manifest's edits can be destroyed and the store still
//!   opens from the WAL. When the WAL behind destroyed edits is gone, open
//!   fails with `Corruption` and moves nothing (a guard; green on main).
//! - **After the edit.** A compaction cut between its manifest sync and its
//!   input deletes: the inputs are named by `RemoveTable`, so they are
//!   deleted, not moved.
//! - **Before the edit.** A compaction cut mid-merge, at an output sync, at
//!   the directory sync or at the edit's append: the outputs present in the
//!   image go to `lost+found`, and the store opens and reads correctly.
//! - **Crash during the moving open** (power loss or process crash at a
//!   random operation of it, several times): no table is ever lost.
//! - **Seeded cycles.** After the destroyed tail, more crash cycles (random
//!   ops, flushes, compactions, cuts, crashes, cut reopens): every open obeys
//!   the rule, `lost+found` only grows and its files never change, and the
//!   data is the model's after some prefix between the last durable point
//!   and the last attempted write.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 100 for the harness, 50 for the aimed
//! cuts), `GLUON_CRASH_SEED=n` replays one.
//! Every failure names its seed.
//!
//! Slice 030 knobs for the seeded harness (`GLUON_AUDIT_KNOBS`, see
//! `tests/audit_util/mod.rs`), off by default: `tears` sets the model knobs
//! on its `SimFs` (G5, G6, G9), and `open-cut` draws a reopen's cut from
//! the whole open, measured on a fork (G1), instead of its first 60 ops.
//! `faults` and `rot` are not wired into this harness (its `check_open`
//! oracle has no notion of an injected error); `crash.rs` and
//! `table_cache_crash.rs` carry them. Nor is `full` (slice 032), for the
//! same reason: an open that runs out of space is an injected error to
//! `check_open`; `full_disk_*` and `crash.rs` cover it, including the
//! `lost/` copy on a full disk.
//!
//! Slice 033 (WAL v2): the slice 031 tolerance of WAL v1 tail refusals
//! (ruling 1) is gone. Every reopen is paranoid, as the store's default,
//! and a refusal of a torn or stale unsynced WAL tail fails the seed: the
//! v2 synced-length watermark tells such a tail from damage by proof.
//!
//! Slice 031 knobs, honoured by the seeded harness through its `SimFs`:
//! `reorder` (G3: the open's renames into `lost/` and its manifest install
//! may survive a power loss out of order), `stale` (G4) and `torn-sector`
//! (G14). Not honoured: `evict` (G7): no sync fails in this suite, so a
//! process image never holds a lost write to evict (its firing counter stays
//! 0).
//!
//! Readings these tests rely on (see the slice report):
//! - The recovered manifest is the one `CURRENT` names, up to its torn tail.
//!   A table whose `RemoveTable` edit sits in an older manifest (an open
//!   crashed after installing its new manifest and before its deletes) is
//!   not provably dead for the next open, so it goes to `lost+found`; the
//!   global checks allow either outcome for such a table, but never its
//!   loss.
//! - Rule (b) ("a table the same open has just rebuilt itself") never
//!   applies: open builds no table today.
//! - `Db::lost_found` lists the file names moved by the open that returned
//!   the `Db`, ascending.

mod audit_util;
mod bg_util;
mod store_safety_util;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bg_util::{Ev, HookFs, is_log, is_manifest, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::manifest::recover;
use gluon_storage::{Db, Error, Options};
use store_safety_util::*;

const DIR: &str = "/db";

fn dir() -> &'static Path {
    Path::new(DIR)
}

fn opts(mode: Background) -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 3 << 10;
        o.wal_segment_bytes = 2 << 10;
        o.block_bytes = 256;
        o.table_bytes = 3 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 12 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 32 << 10;
        o.background = mode;
        o.max_imms = 2;
        o.l0_stop_trigger = 12;
        o
    }
}

/// Options under which nothing is triggered by size: flushes and
/// compactions happen only when a test asks.
fn quiet() -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = opts(Background::Manual);
        o.memtable_bytes = 1 << 20;
        o.wal_segment_bytes = 1 << 20;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o
    }
}

fn sim_fs(sim: &SimFs) -> Arc<dyn Fs> {
    Arc::new(sim.clone())
}

// ---------------------------------------------------------------------------
// KeepFs: deletes deferred forever

/// An `Fs` over a `SimFs` that, while `keep` is set, skips every `remove`
/// of a table (`*.gtb`) or a WAL segment (`wal/*.log`) and reports success:
/// the store as if every such delete were deferred. Everything else is
/// forwarded.
#[derive(Debug)]
struct KeepFs {
    inner: SimFs,
    keep: AtomicBool,
}

impl KeepFs {
    fn new(inner: &SimFs) -> Arc<KeepFs> {
        Arc::new(KeepFs {
            inner: inner.clone(),
            keep: AtomicBool::new(true),
        })
    }
}

impl Fs for KeepFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        if self.keep.load(Ordering::SeqCst) && (is_table(path) || is_log(path)) {
            return Ok(());
        }
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// Destroying a manifest tail

/// How a manifest tail is destroyed (ruling 11's shapes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Damage {
    /// Every byte from the first destroyed record to the end is zero.
    Zero,
    /// Every byte from it to the end is random.
    Random,
    /// The file is cut at the record's start.
    CutAtRecord,
    /// The file is cut inside the record's frame.
    CutInFrame,
    /// The 32-byte frame of every destroyed record is zeroed; payloads stay.
    ZeroFrames,
}

const DAMAGES: [Damage; 5] = [
    Damage::Zero,
    Damage::Random,
    Damage::CutAtRecord,
    Damage::CutInFrame,
    Damage::ZeroFrames,
];

/// Destroys the current manifest from accepted record `from` (at least 1:
/// the snapshot record stays) to the end, durably. Asserts that recovery
/// reads it as a torn tail, i.e. that this is ruling 11's case, and returns
/// the destroyed records' payloads.
fn destroy_tail(fs: &Arc<dyn Fs>, from: usize, how: Damage, rng: &mut SimRng) -> Vec<Vec<u8>> {
    let path = current_manifest(&**fs, dir());
    let mut b = fs.read_all(&path).unwrap();
    let recs = accepted_records(&b);
    assert!(
        from >= 1 && from < recs.len(),
        "record {from} of {}",
        recs.len()
    );
    let start = recs[from].start;
    match how {
        Damage::Zero => b[start..].fill(0),
        Damage::Random => b[start..]
            .iter_mut()
            .for_each(|x| *x = rng.next_u64() as u8),
        Damage::CutAtRecord => b.truncate(start),
        Damage::CutInFrame => b.truncate(start + 1 + rng.below(31) as usize),
        Damage::ZeroFrames => {
            for r in &recs[from..] {
                b[r.start..r.start + 32].fill(0);
            }
        }
    }
    rewrite(&**fs, &path, &b);
    let got = accepted_records(&b);
    assert_eq!(got.len(), from, "{how:?}: records left after the damage");
    if let Err(e) = recover(fs, dir()) {
        panic!("{how:?}: ruling 11: recovery must read a torn tail: {e}");
    }
    recs[from..].iter().map(|r| r.payload.clone()).collect()
}

// ---------------------------------------------------------------------------
// Simple cases, SimFs and StdFs

/// Plants unreferenced tables (one above every number in use, one below
/// `next_file` at an unused number) and checks that open moves them to
/// `lost+found`, byte-identical, reports them, keeps them across later
/// opens (reporting nothing then), and that the moves are durable.
fn unreferenced_tables_are_moved(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let mut rng = SimRng::new(0x26_1000);
    let u = universe();
    let mut m = Model::new();
    let db = Db::open(Arc::clone(&fs), d, opts(Background::Inline)).unwrap();
    for i in 0..200 {
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, i % 9 == 0).unwrap();
        m = after;
    }
    db.flush().unwrap();
    db.compact().unwrap();
    db.close().unwrap();

    let used = used_numbers(&*fs, d);
    let low = (1..).find(|n| !used.contains(n)).unwrap();
    assert!(
        low < *used.last().unwrap(),
        "{ctx}: an unused number below the others"
    );
    let high = 0x7fff_0000;
    let planted: BTreeMap<String, Vec<u8>> = [
        (table_name(low), b"orphan below next_file".to_vec()),
        (table_name(high), vec![0xFF; 3000]),
    ]
    .into_iter()
    .collect();
    for (n, b) in &planted {
        plant(&*fs, &d.join(n), b);
    }

    let pre = pre_open(&fs, d);
    let db = Db::open(Arc::clone(&fs), d, opts(Background::Inline)).unwrap();
    check_open(&fs, d, &db, &pre, ctx);
    assert_eq!(
        db.lost_files(),
        planted.keys().cloned().collect::<Vec<_>>(),
        "{ctx}: both planted tables are moved"
    );
    assert_db_eq(&db, &m, &u, ctx);
    db.close().unwrap();

    // Never deleted or reopened later; a later open moves nothing.
    for round in 0..2 {
        let pre = pre_open(&fs, d);
        let db = Db::open(Arc::clone(&fs), d, opts(Background::Inline)).unwrap();
        check_open(&fs, d, &db, &pre, &format!("{ctx}: later open {round}"));
        assert!(db.lost_files().is_empty(), "{ctx}: later open {round}");
        assert_eq!(
            lost_found_files(&*fs, d),
            planted,
            "{ctx}: later open {round}"
        );
        db.put(b"later", b"x").unwrap();
        db.flush().unwrap();
        db.compact().unwrap();
        db.close().unwrap();
        m.insert(b"later".to_vec(), b"x".to_vec());
    }
    let db = Db::open(Arc::clone(&fs), d, opts(Background::Inline)).unwrap();
    assert_db_eq(&db, &m, &u, &format!("{ctx}: last open"));
}

#[test]
fn unreferenced_tables_are_moved_to_lost_found_sim() {
    let sim = SimFs::new();
    unreferenced_tables_are_moved(sim_fs(&sim), dir(), "SimFs");
}

#[test]
fn unreferenced_tables_are_moved_to_lost_found_std() {
    let t = TempDir::new("lost-found");
    unreferenced_tables_are_moved(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}

/// The moves are durable when open returns: every power-loss image taken
/// right after it has each moved table in `lost+found` (byte-identical) and
/// not in the store directory.
#[test]
fn moves_are_durable_when_open_returns() {
    let sim = SimFs::new();
    let fs = sim_fs(&sim);
    let db = Db::open(Arc::clone(&fs), dir(), opts(Background::Inline)).unwrap();
    db.put(b"k", b"v").unwrap();
    db.flush().unwrap();
    db.close().unwrap();
    let names: Vec<String> = (0..4).map(|i| table_name(0x7fff_0000 + i)).collect();
    for (i, n) in names.iter().enumerate() {
        plant(&*fs, &dir().join(n), &vec![i as u8; 100 + i]);
    }
    let db = Db::open(Arc::clone(&fs), dir(), opts(Background::Inline)).unwrap();
    assert_eq!(db.lost_files(), names);
    let mut rng = SimRng::new(0x26_1100);
    for i in 0..64 {
        let img = sim.crash(gluon_storage::fs::CrashKind::PowerLoss, &mut rng);
        let lf = lost_found_files(&img, dir());
        let t = tables(&img, dir());
        for (j, n) in names.iter().enumerate() {
            assert_eq!(
                lf.get(n),
                Some(&vec![j as u8; 100 + j]),
                "power-loss image {i}: lost+found/{n} is not durable"
            );
            assert!(
                !t.contains_key(n),
                "power-loss image {i}: {n} is back in the store"
            );
        }
        let db = Db::open(sim_fs(&img), dir(), opts(Background::Inline))
            .unwrap_or_else(|e| panic!("power-loss image {i}: open: {e}"));
        assert_eq!(
            db.get(b"k").unwrap().as_deref(),
            Some(&b"v"[..]),
            "image {i}"
        );
        assert!(
            db.lost_files().is_empty(),
            "image {i}: nothing left to move"
        );
    }
    drop(db);
}

/// A file already in `lost+found` is never deleted, changed or opened as a
/// table, even when its name is a table name that the version does not
/// reference and its bytes are not a table. (Green on main: step 9 does not
/// look into subdirectories.)
#[test]
fn guard_lost_found_content_is_never_touched() {
    let sim = SimFs::new();
    let fs = sim_fs(&sim);
    let db = Db::open(Arc::clone(&fs), dir(), opts(Background::Inline)).unwrap();
    db.put(b"k", b"v").unwrap();
    db.flush().unwrap();
    db.close().unwrap();
    let lf = dir().join(LOST_DIR);
    plant(&*fs, &lf.join(table_name(1)), b"not a table");
    plant(&*fs, &lf.join(table_name(0x7fff_0000)), b"");
    plant(&*fs, &lf.join("note.txt"), b"anything");
    let before = lost_found_files(&*fs, dir());
    for round in 0..3 {
        let db = Db::open(Arc::clone(&fs), dir(), opts(Background::Inline)).unwrap();
        assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
        db.put(format!("r{round}").as_bytes(), b"x").unwrap();
        db.flush().unwrap();
        db.compact().unwrap();
        db.close().unwrap();
        assert_eq!(lost_found_files(&*fs, dir()), before, "round {round}");
    }
}

// ---------------------------------------------------------------------------
// Aimed cuts: compaction after and before its edit, flush after its edit

/// Builds a store in `Manual` mode with `l0` L0 tables (and an L1 below
/// them if `with_l1`), plus an unflushed memtable; returns the model.
fn build_l0(db: &Db, rng: &mut SimRng, l0: usize, with_l1: bool) -> Model {
    let u = universe();
    let mut m = Model::new();
    let mut round = |m: &mut Model, n: usize| {
        for _ in 0..n {
            let (b, after) = rand_batch(rng, &u, m);
            db.write(&b, false).unwrap();
            *m = after;
        }
        db.flush().unwrap();
    };
    if with_l1 {
        round(&mut m, 40);
        db.compact().unwrap();
    }
    for _ in 0..l0 {
        round(&mut m, 40);
    }
    // Puts only, so the compaction always has output to write.
    for i in 0..10 {
        let k = format!("cold{:02}", i * 2).into_bytes();
        let v = vec![b'p'; 50];
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.sync_wal().unwrap();
    assert_eq!(db.shape().tables.first().copied().unwrap_or(0), l0);
    m
}

/// Where a compaction is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    /// The k-th append to an output table (mid-merge).
    OutputAppend(usize),
    /// The first output sync.
    OutputSync,
    /// The store directory sync before the edit.
    DirSyncBeforeEdit,
    /// The edit's append.
    EditAppend,
    /// The edit's sync: it may or may not have reached the disk.
    EditSync,
    /// The k-th input removal, after the edit is synced.
    InputRemove(usize),
    /// The directory sync after the input removals.
    DirSyncAfterRemoves,
}

impl Cut {
    fn after_edit(self) -> bool {
        matches!(self, Cut::InputRemove(_) | Cut::DirSyncAfterRemoves)
    }
}

/// Arms `hook` to cut power on `sim` at `cut` of the next compaction.
fn arm(hook: &HookFs, sim: &SimFs, cut: Cut) -> Arc<AtomicBool> {
    let fired = Arc::new(AtomicBool::new(false));
    let appends = Arc::new(AtomicUsize::new(0));
    let removes = Arc::new(AtomicUsize::new(0));
    let edited = Arc::new(AtomicBool::new(false));
    let (f, sim) = (Arc::clone(&fired), sim.clone());
    hook.set_hook(move |ev| {
        if f.load(Ordering::SeqCst) {
            return Ok(());
        }
        let hit = match (cut, ev) {
            (Cut::OutputAppend(k), Ev::Append { path, .. }) if is_table(path) => {
                appends.fetch_add(1, Ordering::SeqCst) == k
            }
            (Cut::OutputSync, Ev::Sync(p)) => is_table(p),
            (Cut::DirSyncBeforeEdit, Ev::SyncDir(p)) => {
                *p == dir() && !edited.load(Ordering::SeqCst)
            }
            (Cut::EditAppend, Ev::Append { path, .. }) => is_manifest(path),
            (Cut::EditSync, Ev::Sync(p)) => is_manifest(p),
            (Cut::InputRemove(k), Ev::Remove(p)) if is_table(p) => {
                removes.fetch_add(1, Ordering::SeqCst) == k
            }
            (Cut::DirSyncAfterRemoves, Ev::SyncDir(p)) => {
                *p == dir() && removes.load(Ordering::SeqCst) > 0
            }
            _ => false,
        };
        if let Ev::Append { path, .. } = ev
            && is_manifest(path)
        {
            edited.store(true, Ordering::SeqCst);
        }
        if let Ev::Remove(p) = ev
            && is_table(p)
            && !matches!(cut, Cut::InputRemove(_))
        {
            removes.fetch_add(1, Ordering::SeqCst);
        }
        if hit {
            f.store(true, Ordering::SeqCst);
            sim.cut_power();
        }
        Ok(())
    });
    fired
}

/// A cut before or after the edit. `appends` is the number of table
/// appends the compaction makes (see [`output_appends`]): an
/// `OutputAppend` cut draws its k below it. Unused after the edit.
fn pick_cut(rng: &mut SimRng, after_edit: bool, appends: u64) -> Cut {
    let cut = pick_cut_of(rng, after_edit, appends);
    assert_eq!(cut.after_edit(), after_edit, "{cut:?}");
    cut
}

fn pick_cut_of(rng: &mut SimRng, after_edit: bool, appends: u64) -> Cut {
    if after_edit {
        match rng.below(3) {
            0 => Cut::InputRemove(0),
            1 => Cut::InputRemove(1 + rng.below(2) as usize),
            _ => Cut::DirSyncAfterRemoves,
        }
    } else {
        match rng.below(5) {
            0 => Cut::OutputAppend(rng.below(appends) as usize),
            1 => Cut::OutputSync,
            2 => Cut::DirSyncBeforeEdit,
            3 => Cut::EditAppend,
            _ => Cut::EditSync,
        }
    }
}

/// A compaction cut after its manifest edit is synced and before (or
/// during) its input deletes: the image's manifest names every input in a
/// `RemoveTable` edit, so open deletes the inputs left, moves nothing, and
/// the store reads correctly.
#[test]
fn compaction_cut_after_its_edit_deletes_the_inputs() {
    for_each_seed(
        "compaction_cut_after_its_edit_deletes_the_inputs",
        50,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x26_2000);
            let sim = SimFs::new();
            let hook = HookFs::over(&sim);
            let db = Db::open(hook.clone(), dir(), quiet()).unwrap();
            let with_l1 = rng.chance(1, 2);
            let m = build_l0(&db, &mut rng, 3, with_l1);
            let l0: Vec<u64> = recover(&(Arc::clone(&hook) as Arc<dyn Fs>), dir())
                .unwrap()
                .levels[0]
                .iter()
                .map(|t| t.number)
                .collect();
            let existing: BTreeSet<String> = tables(&sim, dir()).into_keys().collect();
            let cut = pick_cut(&mut rng, true, 0);
            let fired = arm(&hook, &sim, cut);
            assert!(db.compact().is_err(), "{cut:?}: the cut compaction fails");
            assert!(fired.load(Ordering::SeqCst), "{cut:?}: the cut never fired");
            let end = End::pick(&mut rng);
            let img = crash_image(&sim, end, &mut rng);
            drop(db);
            let ctx = format!("{cut:?}, {end:?}");
            let fs = sim_fs(&img);

            let pre = pre_open(&fs, dir());
            for n in &l0 {
                assert!(
                    !pre.verdict.live.contains(n) && pre.verdict.removed.contains(n),
                    "{ctx}: the image's manifest must name input {n} (L0) in a RemoveTable edit"
                );
            }
            if cut == Cut::InputRemove(0) {
                // Nothing was removed before the cut.
                for n in &existing {
                    if pre.verdict.removed.contains(&table_number(n).unwrap()) {
                        assert!(
                            pre.tables.contains_key(n),
                            "{ctx}: input {n} is in the image"
                        );
                    }
                }
            }
            let db = Db::open(Arc::clone(&fs), dir(), quiet())
                .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
            check_open(&fs, dir(), &db, &pre, &ctx);
            assert!(
                db.lost_files().is_empty(),
                "{ctx}: provably dead inputs are not moved"
            );
            assert!(lost_found_files(&*fs, dir()).is_empty(), "{ctx}");
            assert_db_eq(&db, &m, &universe(), &ctx);
        },
    );
}

/// The table appends of the compaction that `compact()` runs over the
/// store `build_l0(_, rng, 3, with_l1)` builds, counted on a dry run over a
/// fresh `SimFs` (the build and the compaction are deterministic in
/// `Manual` mode). Slice 040: a table v2 output is whole 4 KiB pages, one
/// append each, so a small output makes as few as four appends; a fixed
/// range of k (v1: 0..6, many small blocks) could miss the output.
fn output_appends(rng: &SimRng, with_l1: bool) -> u64 {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let db = Db::open(hook.clone(), dir(), quiet()).unwrap();
    build_l0(&db, &mut rng.clone(), 3, with_l1);
    let n = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&n);
    hook.set_hook(move |ev| {
        if matches!(ev, Ev::Append { path, .. } if is_table(path)) {
            c.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    });
    db.compact().expect("dry run: compact");
    hook.clear_hook();
    db.close().expect("dry run: close");
    let n = n.load(Ordering::SeqCst) as u64;
    assert!(n > 0, "dry run: the compaction appended to no table");
    n
}

/// A compaction cut before its manifest edit (mid-merge, at an output sync,
/// at the directory sync, at the edit's append or its sync): the outputs
/// present in the image go to `lost+found` byte-identical (the inputs stay
/// live), the store reads correctly, and a compaction after the reopen
/// works and leaves `lost+found` alone. With a process crash at the edit's
/// append, the outputs exist, so something is always moved.
#[test]
fn compaction_cut_before_its_edit_moves_the_outputs() {
    for_each_seed(
        "compaction_cut_before_its_edit_moves_the_outputs",
        50,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x26_3000);
            let sim = SimFs::new();
            let hook = HookFs::over(&sim);
            let db = Db::open(hook.clone(), dir(), quiet()).unwrap();
            let with_l1 = rng.chance(1, 2);
            let appends = output_appends(&rng, with_l1);
            let m = build_l0(&db, &mut rng, 3, with_l1);
            let inputs: BTreeSet<String> = tables(&sim, dir()).into_keys().collect();
            let cut = pick_cut(&mut rng, false, appends);
            let fired = arm(&hook, &sim, cut);
            assert!(db.compact().is_err(), "{cut:?}: the cut compaction fails");
            assert!(fired.load(Ordering::SeqCst), "{cut:?}: the cut never fired");
            let end = if seed.is_multiple_of(4) {
                End::Process
            } else {
                End::pick(&mut rng)
            };
            let img = crash_image(&sim, end, &mut rng);
            drop(db);
            let ctx = format!("{cut:?}, {end:?}");
            let fs = sim_fs(&img);

            let pre = pre_open(&fs, dir());
            let outputs: Vec<String> = pre
                .tables
                .keys()
                .filter(|n| !inputs.contains(*n))
                .cloned()
                .collect();
            let edit_durable = cut == Cut::EditSync
                && pre
                    .verdict
                    .live
                    .iter()
                    .any(|n| !inputs.contains(&table_name(*n)));
            if !edit_durable {
                for n in &inputs {
                    assert!(
                        pre.verdict.live.contains(&table_number(n).unwrap()),
                        "{ctx}: input {n} is still in the version before the edit"
                    );
                }
            }
            if cut == Cut::EditAppend && end == End::Process {
                assert!(
                    !outputs.is_empty(),
                    "{ctx}: the synced outputs are in the image"
                );
            }
            let db = Db::open(Arc::clone(&fs), dir(), quiet())
                .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
            check_open(&fs, dir(), &db, &pre, &ctx);
            if !edit_durable {
                assert_eq!(
                    db.lost_files(),
                    outputs,
                    "{ctx}: the uncommitted outputs are moved"
                );
            }
            assert_db_eq(&db, &m, &universe(), &ctx);
            let lf = lost_found_files(&*fs, dir());
            db.compact()
                .unwrap_or_else(|e| panic!("{ctx}: compaction after reopen: {e}"));
            assert_db_eq(&db, &m, &universe(), &format!("{ctx}: compacted"));
            db.close().unwrap();
            assert_eq!(
                lost_found_files(&*fs, dir()),
                lf,
                "{ctx}: lost+found after a compaction"
            );
            let db = Db::open(Arc::clone(&fs), dir(), quiet()).unwrap();
            assert!(db.lost_files().is_empty(), "{ctx}: nothing more to move");
            assert_db_eq(&db, &m, &universe(), &format!("{ctx}: reopened"));
        },
    );
}

/// Ruling 11 with a real crash: a flush is cut after its edit is synced and
/// before its WAL deletes, then the manifest tail holding that edit is
/// destroyed. Recovery reads a torn tail, so the version lacks the flushed
/// table; open moves it to `lost+found` byte-identical, and the store reads
/// every write from the WAL.
#[test]
fn flush_edit_lost_to_tail_damage_moves_its_table() {
    for_each_seed(
        "flush_edit_lost_to_tail_damage_moves_its_table",
        50,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x26_4000);
            let sim = SimFs::new();
            let hook = HookFs::over(&sim);
            let db = Db::open(hook.clone(), dir(), quiet()).unwrap();
            let u = universe();
            let mut m = Model::new();
            let write = |db: &Db, m: &mut Model, rng: &mut SimRng, n: usize| {
                for _ in 0..n {
                    let (b, after) = rand_batch(rng, &u, m);
                    db.write(&b, false).unwrap();
                    *m = after;
                }
            };
            write(&db, &mut m, &mut rng, 30);
            db.flush().unwrap();
            write(&db, &mut m, &mut rng, 30);
            let before: BTreeSet<String> = tables(&sim, dir()).into_keys().collect();
            {
                let (fired, sim2) = (Arc::new(AtomicBool::new(false)), sim.clone());
                hook.set_hook(move |ev| {
                    if let Ev::Remove(p) = ev
                        && is_log(p)
                        && !fired.swap(true, Ordering::SeqCst)
                    {
                        sim2.cut_power();
                    }
                    Ok(())
                });
            }
            assert!(db.flush().is_err(), "the flush is cut at its WAL delete");
            let end = End::pick(&mut rng);
            let img = crash_image(&sim, end, &mut rng);
            drop(db);
            let fs = sim_fs(&img);
            let flushed: Vec<String> = tables(&img, dir())
                .into_keys()
                .filter(|n| !before.contains(n))
                .collect();
            assert_eq!(
                flushed.len(),
                1,
                "{end:?}: the cut flush's table is durable"
            );
            let recs = accepted_records(&fs.read_all(&current_manifest(&*fs, dir())).unwrap());
            let how = DAMAGES[rng.below(DAMAGES.len() as u64) as usize];
            let ctx = format!("{end:?}, {how:?}");
            let destroyed = destroy_tail(&fs, recs.len() - 1, how, &mut rng);
            let added: Vec<u64> = destroyed.iter().flat_map(|p| payload_tables(p).0).collect();
            assert_eq!(
                added,
                vec![table_number(&flushed[0]).unwrap()],
                "{ctx}: the destroyed record is the flush's edit"
            );

            let pre = pre_open(&fs, dir());
            let db = Db::open(Arc::clone(&fs), dir(), quiet())
                .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
            check_open(&fs, dir(), &db, &pre, &ctx);
            assert_eq!(db.lost_files(), flushed, "{ctx}");
            assert_db_eq(&db, &m, &u, &ctx);
        },
    );
}

/// When the WAL behind destroyed edits is gone (a flush's edit destroyed
/// after its WAL segments were deleted), the floor segment is missing:
/// open fails with `Corruption` and changes nothing, neither deleting nor
/// moving any table. (Green on main.)
#[test]
fn guard_destroyed_tail_without_its_wal_fails_open_and_moves_nothing() {
    for how in DAMAGES {
        let mut rng = SimRng::new(0x26_4100);
        let sim = SimFs::new();
        let fs = sim_fs(&sim);
        let db = Db::open(Arc::clone(&fs), dir(), quiet()).unwrap();
        for i in 0..3 {
            for j in 0..30 {
                db.put(format!("k{i}-{j}").as_bytes(), b"v").unwrap();
            }
            db.flush().unwrap();
        }
        db.close().unwrap();
        let recs = accepted_records(&fs.read_all(&current_manifest(&*fs, dir())).unwrap());
        assert!(recs.len() >= 4, "snapshot and three flush edits");
        destroy_tail(&fs, 1, how, &mut rng);
        let before = tree(&*fs, dir());
        let r = Db::open(Arc::clone(&fs), dir(), quiet());
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{how:?}: {:?}",
            r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
        );
        drop(r);
        let after = tree(&*fs, dir());
        assert!(
            after == before,
            "{how:?}: a failed open changed the store: {}",
            tree_diff(&before, &after)
        );
    }
}

// ---------------------------------------------------------------------------
// The seeded harness

/// One seed of the harness; see the module docs.
struct Run {
    seed: u64,
    rng: SimRng,
    u: Vec<Vec<u8>>,
    sim: SimFs,
    /// Every file ever seen in `lost+found` after a successful open: it must
    /// stay in every later image, byte-identical across process crashes.
    lf_all: BTreeMap<String, Vec<u8>>,
    /// A power loss happened since `lf_all`'s bytes were last observed. A
    /// moved file whose data was never synced (an uncommitted output that a
    /// process crash left in the page cache) may then lose those bytes, as
    /// any unsynced file may: `rename` and `sync_dir` make its name durable,
    /// not its data. Its name must survive regardless.
    power_lost: bool,
    /// Opens cut by a crash so far.
    cut_opens: u64,
    step: String,
}

impl fmt::Debug for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Run").field("seed", &self.seed).finish()
    }
}

impl Run {
    fn ctx(&self) -> String {
        format!("seed {}: {}", self.seed, self.step)
    }

    fn mode(&self) -> Background {
        if self.seed.is_multiple_of(2) {
            Background::Inline
        } else {
            Background::Manual
        }
    }

    /// Random writes, flushes and compactions on `db`; returns the model
    /// states after each attempted write and the index of the last durable
    /// one, stopping at the first error.
    fn ops(&mut self, db: &Db, base: &Model, n: usize) -> (Vec<Model>, usize) {
        let mut states = vec![base.clone()];
        let mut lo = 0;
        for _ in 0..n {
            let r = match self.rng.below(20) {
                0 => db.flush().map(|()| lo = states.len() - 1),
                1 => db.compact(),
                2 => db.sync_wal().map(|()| lo = states.len() - 1),
                3 if self.mode() == Background::Manual => db.run_background_once().map(|_| ()),
                _ => {
                    let cur = states.last().unwrap().clone();
                    let (b, after) = rand_batch(&mut self.rng, &self.u, &cur);
                    let sync = self.rng.chance(1, 4);
                    let r = db.write(&b, sync);
                    if !matches!(r, Err(Error::Poisoned)) {
                        states.push(after);
                    }
                    if r.is_ok() && sync {
                        lo = states.len() - 1;
                    }
                    r.map(|_| ())
                }
            };
            if r.is_err() {
                break;
            }
            if self.mode() == Background::Manual {
                // Keep sealed memtables and L0 from stalling the writer:
                // nothing else runs background work in Manual mode.
                let s = db.shape();
                let r = if s.imms >= 1 {
                    db.run_background_once().map(|_| ())
                } else if s.tables.first().copied().unwrap_or(0) >= 6 {
                    db.compact()
                } else {
                    Ok(())
                };
                if r.is_err() {
                    break;
                }
            }
        }
        (states, lo)
    }

    /// Checks that every file ever seen in `lost+found` is still in `fs`,
    /// byte-identical unless a power loss happened since (see
    /// `power_lost`); then takes the bytes `fs` shows as the reference.
    ///
    /// It may be back in the store directory: an open cut after its
    /// renames and before its directory syncs leaves a move that is visible
    /// but not durable, and an open that then moves nothing has no reason to
    /// sync `lost+found`, so a later power loss can undo that move. The
    /// table is not lost: the next open moves it again ([`check_open`]).
    fn check_lf_kept(&mut self, fs: &dyn Fs) {
        let lf = lost_found_files(fs, dir());
        let top = tables(fs, dir());
        for (n, b) in &mut self.lf_all {
            let Some(now) = lf.get(n).or_else(|| top.get(n)) else {
                panic!(
                    "seed {}: {}: lost+found/{n} was lost (neither in lost+found nor back \
                     in the store directory)",
                    self.seed, self.step
                );
            };
            assert!(
                self.power_lost || now == b,
                "seed {}: {}: lost+found/{n} changed with no power loss",
                self.seed,
                self.step
            );
            b.clone_from(now);
        }
        self.power_lost = false;
    }

    /// A crash image of `fs`, noting a power loss.
    fn crash(&mut self, fs: &SimFs, end: End) -> SimFs {
        if end != End::Process {
            self.power_lost = true;
        }
        crash_image(fs, end, &mut self.rng)
    }

    /// Opens the image, possibly crashing the first attempts at a random
    /// operation; checks the rule after the successful open, and that
    /// `must_keep` tables are in `lost+found` and `may_go` tables are not
    /// in the store directory. Returns the image and the `Db`.
    fn reopen(
        &mut self,
        mut img: SimFs,
        must_keep: &BTreeMap<String, Vec<u8>>,
        may_go: &BTreeMap<String, Vec<u8>>,
    ) -> (SimFs, Db) {
        let mut cuts = 0;
        loop {
            self.check_lf_kept(&img);
            let fs = sim_fs(&img);
            let pre = pre_open(&fs, dir());
            let cut = cuts < 3 && self.rng.chance(1, 2);
            if cut {
                let n = if audit_util::Knobs::from_env().open_cut {
                    let o = opts(self.mode());
                    let total =
                        audit_util::open_ops(&img, |f| Db::open(sim_fs(f), dir(), o).is_ok());
                    self.rng.below(total + 1)
                } else {
                    self.rng.below(60)
                };
                img.cut_power_after(n);
            }
            // Slice 033: paranoid, with no WAL v1 tail tolerance.
            let r = Db::open(
                Arc::clone(&fs),
                dir(),
                audit_util::paranoid(opts(self.mode()), true),
            );
            match r {
                Ok(db) if !img.is_powered_off() => {
                    // Disarm a cut the open did not reach.
                    img.cut_power_after(u64::MAX);
                    let ctx = format!("{} (after {cuts} cut opens)", self.ctx());
                    check_open(&fs, dir(), &db, &pre, &ctx);
                    let lf = lost_found_files(&*fs, dir());
                    let t = tables(&*fs, dir());
                    for (n, b) in must_keep {
                        // Slice 030 (F6): or deleted, when lost+found holds
                        // a copy of it under another name (`check_open`).
                        assert!(
                            lf.get(n) == Some(b)
                                || lf.iter().any(|(m, x)| m != n && same_table_bytes(x, b)),
                            "{ctx}: table {n} must be in lost+found"
                        );
                    }
                    for (n, b) in may_go {
                        assert!(
                            !t.contains_key(n),
                            "{ctx}: dead table {n} is still in the store"
                        );
                        if let Some(x) = lf.get(n) {
                            assert!(x == b, "{ctx}: lost+found/{n} changed");
                        }
                    }
                    self.lf_all.extend(lf);
                    return (img, db);
                }
                r => {
                    // The cut struck (the open failed, or returned on a dead
                    // file system): crash and try again.
                    assert!(cut, "{}: uncut open failed: {:?}", self.ctx(), r.err());
                    drop(r);
                    cuts += 1;
                    self.cut_opens += 1;
                    let end = End::pick(&mut self.rng);
                    img = self.crash(&img, end);
                }
            }
        }
    }
}

/// The harness (see the module docs): sessions over [`KeepFs`], a destroyed
/// manifest tail, a reopen that may itself crash several times, then crash
/// cycles. Every open must obey the rule; no table that is not provably
/// dead is ever lost.
///
/// With 20 or more seeds, every case must have occurred: tables only
/// destroyed edits named (to move), tables a surviving `RemoveTable` names
/// (to delete), crashed reopens, and tables moved by a reopen after a crash
/// cycle (uncommitted outputs).
#[test]
fn lost_found_crash_cycles() {
    let seen = std::sync::Mutex::new(Seen::default());
    for_each_seed("lost_found_crash_cycles", 100, |seed| {
        let mut r = Run {
            seed,
            rng: SimRng::new(seed ^ 0x26_5000),
            u: universe(),
            sim: audit_util::Knobs::from_env().sim(),
            lf_all: BTreeMap::new(),
            power_lost: false,
            cut_opens: 0,
            step: "session 0".into(),
        };
        let mode = r.mode();

        // Session 0: a normal store with a few tables.
        let db = Db::open(sim_fs(&r.sim), dir(), opts(mode)).unwrap();
        let (states, _) = r.ops(&db, &Model::new(), 150);
        let mut m = states.last().unwrap().clone();
        db.sync_wal().unwrap();
        db.close().unwrap();

        // Session 1, with deletes deferred: flushes and compactions add and
        // remove tables, and nothing is deleted.
        r.step = "session 1".into();
        let keep = KeepFs::new(&r.sim);
        let db = Db::open(keep.clone(), dir(), opts(mode)).unwrap();
        let n1 = 250 + r.rng.below(150) as usize;
        let (states, _) = r.ops(&db, &m, n1);
        m = states.last().unwrap().clone();
        db.flush().unwrap();
        db.sync_wal().unwrap();
        db.close().unwrap();
        keep.keep.store(false, Ordering::SeqCst);
        let end = End::pick(&mut r.rng);
        r.sim = crash_image(&r.sim, end, &mut r.rng);

        // The destroyed tail.
        let fs = sim_fs(&r.sim);
        let recs = accepted_records(&fs.read_all(&current_manifest(&*fs, dir())).unwrap());
        assert!(
            recs.len() >= 3,
            "seed {seed}: session 1 wrote edits ({})",
            recs.len()
        );
        let from = 1 + r.rng.below(recs.len() as u64 - 1) as usize;
        let how = DAMAGES[r.rng.below(DAMAGES.len() as u64) as usize];
        r.step = format!("{end:?} after session 1, tail destroyed from record {from} by {how:?}");
        destroy_tail(&fs, from, how, &mut r.rng);
        let pre = pre_open(&fs, dir());
        let mut must_keep = BTreeMap::new();
        let mut may_go = BTreeMap::new();
        for (n, b) in &pre.tables {
            let num = table_number(n).unwrap();
            if pre.verdict.removed.contains(&num) {
                may_go.insert(n.clone(), b.clone());
            } else if !pre.verdict.live.contains(&num) {
                must_keep.insert(n.clone(), b.clone());
            }
        }
        let img = r.sim.clone();
        let (img, db) = r.reopen(img, &must_keep, &may_go);
        r.sim = img;
        assert_db_eq(&db, &m, &r.u, &r.ctx());
        drop(db);
        let mut cycle_moves = 0;

        // Crash cycles.
        for cycle in 0..3 {
            r.step = format!("cycle {cycle}");
            let fs = sim_fs(&r.sim);
            let pre = pre_open(&fs, dir());
            let db = Db::open(Arc::clone(&fs), dir(), opts(mode))
                .unwrap_or_else(|e| panic!("{}: open: {e}", r.ctx()));
            check_open(&fs, dir(), &db, &pre, &r.ctx());
            assert!(
                db.lost_files().is_empty(),
                "{}: a clean reopen moves nothing",
                r.ctx()
            );
            if r.rng.chance(3, 4) {
                r.sim.cut_power_after(r.rng.below(300));
            }
            let (states, lo) = r.ops(&db, &m, 200);
            let end = End::pick(&mut r.rng);
            let sim = r.sim.clone();
            let img = r.crash(&sim, end);
            drop(db);
            r.step = format!("cycle {cycle}, {end:?}");
            let (img, db) = r.reopen(img, &BTreeMap::new(), &BTreeMap::new());
            r.sim = img;
            cycle_moves += db.lost_files().len() as u64;
            let got = db.scan(b"", None, usize::MAX).unwrap();
            let Some(k) = (lo..states.len()).find(|&k| pairs(&states[k]) == got) else {
                panic!(
                    "{}: recovered state is no prefix in [{lo}, {}]: {}",
                    r.ctx(),
                    states.len() - 1,
                    diff(&got, &pairs(&states[states.len() - 1]))
                );
            };
            m = states[k].clone();
            assert_db_eq(&db, &m, &r.u, &r.ctx());
            drop(db);
        }
        let sim = r.sim.clone();
        r.check_lf_kept(&sim);
        let mut s = seen.lock().unwrap_or_else(|e| e.into_inner());
        s.seeds += 1;
        s.must_keep += u64::from(!must_keep.is_empty());
        s.may_go += u64::from(!may_go.is_empty());
        s.cut_opens += r.cut_opens;
        s.cycle_moves += cycle_moves;
    });
    let s = seen.into_inner().unwrap_or_else(|e| e.into_inner());
    eprintln!("lost_found_crash_cycles: {s:?}",);
    // Slice 031 (review L5): what the new knobs changed.
    eprintln!(
        "store_safety_lost_found: knob firings: {}",
        audit_util::knob_firings()
    );
    if s.seeds >= 20 {
        assert!(
            s.must_keep > 0 && s.may_go > 0 && s.cut_opens > 0 && s.cycle_moves > 0,
            "a case never occurred over {} seeds: {s:?}",
            s.seeds
        );
    }
}

/// What the harness exercised, over all seeds.
#[derive(Debug, Default)]
struct Seen {
    seeds: u64,
    /// Seeds whose destroyed tail left tables to move.
    must_keep: u64,
    /// Seeds whose destroyed-tail image had tables a `RemoveTable` names.
    may_go: u64,
    /// Opens cut by a crash.
    cut_opens: u64,
    /// Tables moved by reopens after crash cycles.
    cycle_moves: u64,
}
