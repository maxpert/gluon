//! Slice RPR-1, item 1: a flush and a compaction write their tables as
//! `build-{n:016x}.gtb` and rename them, all together, right before the
//! manifest edit that lists them. So `lost/` grows only when a process dies
//! between a step's first rename and its edit.
//!
//! - [`no_cut_in_a_flush_grows_lost`], [`no_cut_in_a_compaction_grows_lost`]
//!   and [`no_cut_in_a_flushing_open_grows_lost`]: the step is ended at every
//!   one of its operations by a kill, a power loss and an I/O error.
//! - A stray `build-` file: a read-only open ignores it, a writing one
//!   deletes it, and one that fails on damage deletes nothing.
//! - A compaction that stops on a corrupt input leaves nothing behind.
//!
//! No test draws a seed: the cuts are exhaustive.

mod bg_util;
mod store_safety_util;

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use bg_util::{Ev, HookFs, is_manifest};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};
use store_safety_util::*;

fn dir() -> &'static Path {
    Path::new("/db")
}

fn arc(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// Nothing flushes or compacts unless the test asks. Every write is synced,
/// so the model is exact after any crash.
fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 8 << 10;
    o.table_bytes = 4 << 10;
    o.l0_compaction_trigger = 64;
    o.block_cache_bytes = 32 << 10;
    o.reserve_bytes = Some(0);
    o.sync_writes = true;
    o.background = Background::Manual;
    o
}

/// [`opts`], with a replay that flushes at the end of almost every segment
/// of [`long_log`].
fn flushing() -> Options {
    let mut o = opts();
    o.memtable_range_del_bytes = 4 << 10;
    o
}

fn open(fs: Arc<dyn Fs>, o: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, dir(), o)
}

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn contents(db: &Db) -> Pairs {
    db.scan(b"", None, usize::MAX).expect("scan")
}

/// Keys `from..to`, 1 KiB each, unlike in every round.
fn puts(db: &Db, from: u32, to: u32, round: u8) {
    for i in from..to {
        let mut v = format!("value {i} of round {round} ").into_bytes();
        v.extend((0..1000u32).map(|j| (i.wrapping_mul(31) ^ j.wrapping_mul(7)) as u8 ^ round));
        db.put(format!("k{i:03}").as_bytes(), &v).expect("put");
    }
}

fn build_name(n: u64) -> String {
    format!("build-{n:016x}.gtb")
}

fn is_build(name: &str) -> bool {
    name.strip_prefix("build-")
        .is_some_and(|n| table_number(n).is_some())
}

fn builds(fs: &dyn Fs) -> Vec<String> {
    let names = fs.list(dir()).expect("list");
    names.into_iter().filter(|n| is_build(n)).collect()
}

// ───────────────────────────── a step ended at every operation ─────────────────────────────

/// How far the step had come when it ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Listed {
    No,
    /// The manifest edit is written, but not known to be durable.
    Maybe,
    Yes,
}

#[derive(Debug, Clone, Copy)]
struct Seen {
    /// Operations so far that change the disk, the one that ends the step
    /// included.
    ops: u64,
    /// Tables renamed to their final names.
    renamed: usize,
    listed: Listed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Kill,
    PowerLoss,
    /// One operation fails, and the process goes on.
    IoError,
}

/// Ends the step at its `k`-th (from 0) operation that changes the disk.
/// `opening`: the edit is the switch of `CURRENT`, else a manifest append.
fn end_at(hook: &HookFs, sim: &SimFs, k: u64, end: End, opening: bool) -> Arc<Mutex<Seen>> {
    let seen = Arc::new(Mutex::new(Seen {
        ops: 0,
        renamed: 0,
        listed: Listed::No,
    }));
    let (s, sim) = (Arc::clone(&seen), sim.clone());
    let current = dir().join("CURRENT");
    hook.set_hook(move |ev| {
        if matches!(ev, Ev::Open(_) | Ev::Read { .. }) || sim.is_powered_off() {
            return Ok(());
        }
        let mut s = s.lock().unwrap();
        let at = s.ops;
        s.ops += 1;
        if at == k {
            if end == End::IoError {
                return Err(io::Error::other("planted by the test"));
            }
            sim.cut_power();
            return Ok(());
        }
        let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_owned();
        match ev {
            Ev::Rename(from, _) if is_build(&name(from)) => s.renamed += 1,
            Ev::Rename(_, to) if opening && *to == current => s.listed = Listed::Maybe,
            Ev::SyncDir(d) if opening && *d == dir() && s.listed == Listed::Maybe => {
                s.listed = Listed::Yes;
            }
            Ev::Append { path, .. } if !opening && is_manifest(path) => s.listed = Listed::Maybe,
            Ev::Sync(p) if !opening && is_manifest(p) => s.listed = Listed::Yes,
            _ => {}
        }
        Ok(())
    });
    seen
}

/// What the ends of a sweep reached, so that none passes by never getting
/// there.
#[derive(Debug, Default)]
struct Reached {
    /// The most `build-` files an end left.
    builds: usize,
    /// The most tables a next open moved to `lost/`.
    lost: usize,
    /// The most tables renamed.
    renamed: usize,
}

/// The next open of `img`, which a step that had come to `seen` left.
fn check_next_open(img: &SimFs, seen: Seen, exact: bool, model: &Pairs, ctx: &str) -> usize {
    let db = open(arc(img), opts()).unwrap_or_else(|e| panic!("{ctx}: the next open: {e}"));
    assert_eq!(builds(img), [""; 0], "{ctx}: left after the next open");
    assert!(contents(&db) == *model, "{ctx}: the data differs");
    let lost = lost_found_files(img, dir()).len();
    assert_eq!(db.lost_files().len(), lost, "{ctx}: Db::lost_files");
    let most = if seen.listed == Listed::Yes {
        0
    } else {
        seen.renamed
    };
    assert!(
        lost <= most && (!exact || lost == most),
        "{ctx}: {lost} tables in lost/, {seen:?}"
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    lost
}

type Step<'a> = &'a dyn Fn(Arc<dyn Fs>, Option<&Db>) -> gluon_storage::Result<()>;

/// Runs `step` on forks of `base`, ended at every operation in every way.
/// `prepare` opens the store before the hook is set (`None`: the step is
/// the open).
fn sweep(
    base: &SimFs,
    prepare: Option<&dyn Fn(Arc<dyn Fs>) -> Db>,
    step: Step<'_>,
    model: &Pairs,
) -> Reached {
    let mut reached = Reached::default();
    for end in [End::Kill, End::PowerLoss, End::IoError] {
        for k in 0.. {
            assert!(k < 1000, "{end:?}: never whole");
            let ctx = format!("{end:?} at operation {k}");
            let sim = base.fork();
            sim.set_reorder_dir_ops(true);
            let hook = HookFs::over(&sim);
            let db = prepare.map(|p| p(hook.clone()));
            let before = tables(&sim, dir());
            let seen = end_at(&hook, &sim, k, end, prepare.is_none());
            let r = step(hook.clone(), db.as_ref());
            let seen = *seen.lock().unwrap();
            hook.clear_hook();
            reached.renamed = reached.renamed.max(seen.renamed);
            if seen.ops <= k {
                r.unwrap_or_else(|e| panic!("{ctx}: nothing ended it: {e}"));
                break;
            }
            // Of a kill, exactly the renamed tables are in lost/.
            let sure = seen.listed != Listed::Maybe;
            match end {
                End::Kill => {
                    let img = sim.crash(CrashKind::Process, &mut SimRng::new(k));
                    reached.builds = reached.builds.max(builds(&img).len());
                    let lost = check_next_open(&img, seen, sure, model, &ctx);
                    reached.lost = reached.lost.max(lost);
                }
                End::PowerLoss => {
                    for seed in 0..4 {
                        let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
                        let ctx = format!("{ctx}, seed {seed}");
                        check_next_open(&img, seen, false, model, &ctx);
                    }
                }
                End::IoError => {
                    if prepare.is_none() && seen.listed == Listed::No {
                        // The failed open cleaned up after itself, and the
                        // renamed tables too.
                        assert_eq!(builds(&sim), [""; 0], "{ctx}: left by the failed open");
                        assert_eq!(tables(&sim, dir()), before, "{ctx}: the tables");
                        let none = Seen { renamed: 0, ..seen };
                        drop(db);
                        check_next_open(&sim, none, true, model, &ctx);
                        continue;
                    }
                    drop(db);
                    check_next_open(&sim, seen, false, model, &ctx);
                }
            }
        }
    }
    reached
}

#[test]
fn no_cut_in_a_flush_grows_lost() {
    let base = SimFs::new();
    let db = open(arc(&base), opts()).expect("open");
    puts(&db, 0, 4, 0);
    let model = contents(&db);
    drop(db);
    let prepare = |fs| open(fs, opts()).expect("open");
    let reached = sweep(
        &base,
        Some(&prepare),
        &|_, db| db.expect("a store").flush(),
        &model,
    );
    assert_eq!(
        (reached.builds, reached.lost, reached.renamed),
        (1, 1, 1),
        "{reached:?}"
    );
}

#[test]
fn no_cut_in_a_compaction_grows_lost() {
    let base = SimFs::new();
    let db = open(arc(&base), opts()).expect("open");
    puts(&db, 0, 12, 0);
    db.flush().expect("flush");
    db.compact().expect("compact");
    puts(&db, 2, 8, 1);
    db.flush().expect("flush");
    puts(&db, 6, 12, 2);
    db.delete(b"k000").expect("delete");
    db.flush().expect("flush");
    let model = contents(&db);
    db.close().expect("close");
    let prepare = |fs| open(fs, opts()).expect("open");
    let reached = sweep(
        &base,
        Some(&prepare),
        &|_, db| db.expect("a store").compact(),
        &model,
    );
    assert!(reached.renamed >= 3, "fixture: the outputs: {reached:?}");
    assert_eq!(
        (reached.builds, reached.lost),
        (reached.renamed, reached.renamed),
        "{reached:?}"
    );
}

/// A log of several segments, each with range deletes past [`flushing`]'s
/// cap.
fn long_log() -> (SimFs, Pairs) {
    let fs = SimFs::new();
    let db = open(arc(&fs), opts()).expect("open");
    for round in 0..3u8 {
        puts(&db, 0, 4, round);
        for i in 0..40u32 {
            let start = format!("r{round}{i:03}{}", "x".repeat(90)).into_bytes();
            let end = format!("r{round}{i:03}{}", "y".repeat(90)).into_bytes();
            db.delete_range(&start, Some(&end)).expect("delete_range");
        }
    }
    let model = contents(&db);
    drop(db);
    (fs, model)
}

/// The step is an open whose replay flushes: its tables are listed by the
/// new manifest, so they are renamed after the last of them is written.
#[test]
fn no_cut_in_a_flushing_open_grows_lost() {
    let (base, model) = long_log();
    let reached = sweep(&base, None, &|fs, _| open(fs, flushing()).map(drop), &model);
    assert!(reached.renamed >= 2, "fixture: the flushes: {reached:?}");
    assert_eq!(
        (reached.builds, reached.lost),
        (reached.renamed, reached.renamed),
        "{reached:?}"
    );
}

// ───────────────────────────── a stray build- file ─────────────────────────────

/// A closed store with a table and a log.
fn a_store() -> (SimFs, Pairs) {
    let fs = SimFs::new();
    let db = open(arc(&fs), opts()).expect("open");
    puts(&db, 0, 4, 0);
    db.flush().expect("flush");
    puts(&db, 2, 6, 1);
    let model = contents(&db);
    db.close().expect("close");
    (fs, model)
}

#[test]
fn a_stray_build_file_goes_only_with_a_writing_open() {
    let (fs, model) = a_store();
    let high = *used_numbers(&fs, dir()).last().expect("a number") + 7;
    let table = tables(&fs, dir()).into_values().next().expect("a table");
    let stray = [build_name(high), build_name(1)];
    plant(&fs, &dir().join(&stray[0]), &table);
    plant(&fs, &dir().join(&stray[1]), b"torn");
    let others = [
        "build-1.gtb".to_owned(),
        format!("build-{high:016X}.gtb").replace("build-0", "build-A"),
        format!("build-{high:016x}.gtb.1"),
        format!("build-{high:016x}.log"),
        format!("build-{high:016x}"),
        format!("build-{:016x}.gtb", u64::MAX),
        format!("xbuild-{high:016x}.gtb"),
    ];
    for n in &others {
        plant(&fs, &dir().join(n), b"not ours");
    }

    let before = tree(&fs, dir());
    let mut ro = opts();
    ro.read_only = true;
    let db = open(arc(&fs), ro).expect("a read-only open");
    assert_eq!(contents(&db), model);
    assert_eq!(db.recovery_report().unreferenced, [""; 0]);
    drop(db);
    let after = tree(&fs, dir());
    assert!(before == after, "{}", tree_diff(&before, &after));

    let db = open(arc(&fs), opts()).expect("open");
    let now = fs.list(dir()).expect("list");
    for n in &stray {
        assert!(!now.contains(n), "{n} is left: {now:?}");
    }
    for n in &others {
        assert!(now.contains(n), "{n} is gone: {now:?}");
    }
    assert_eq!(lost_found_files(&fs, dir()), BTreeMap::new());
    assert_eq!(contents(&db), model);
    // No number of a build is used again: the open took one above it.
    assert!(used_numbers(&fs, dir()).last() > Some(&high));
    db.close().expect("close");
}

/// An open that fails on damage deletes and changes nothing.
#[test]
fn a_failed_open_leaves_a_stray_build_file() {
    let (base, _) = a_store();
    plant(&base, &dir().join(build_name(0x100)), b"torn");
    let wal = dir().join("wal");
    let segments: Vec<PathBuf> = base
        .list(&wal)
        .expect("list")
        .iter()
        .map(|n| wal.join(n))
        .collect();
    let table = dir().join(tables(&base, dir()).keys().next().expect("a table"));
    type Damage<'a> = &'a dyn Fn(&SimFs);
    let cases: [(&str, Damage<'_>); 4] = [
        ("a table's footer", &|fs| {
            let mut b = fs.read_all(&table).expect("read");
            let at = b.len() - TABLE_PAGE + 0x90;
            b[at] ^= 1;
            rewrite(fs, &table, &b);
        }),
        ("a missing table", &|fs| {
            fs.remove(&table).expect("remove");
        }),
        ("no log", &|fs| {
            for s in &segments {
                fs.remove(s).expect("remove");
            }
        }),
        ("no CURRENT", &|fs| {
            fs.remove(&dir().join("CURRENT")).expect("remove");
        }),
    ];
    for (what, damage) in cases {
        let fs = base.fork();
        damage(&fs);
        let before = tree(&fs, dir());
        let r = open(arc(&fs), opts());
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: {:?}",
            r.map(drop)
        );
        let after = tree(&fs, dir());
        assert!(before == after, "{what}: {}", tree_diff(&before, &after));
    }
}

// ───────────────────────────── a failing build ─────────────────────────────

/// The compaction reads a corrupt input after it finished outputs: they and
/// the open one are removed at once, and the store goes on.
#[test]
fn a_build_stopped_by_a_corrupt_input_leaves_nothing() {
    let fs = SimFs::new();
    let mut whole = opts();
    whole.table_bytes = 1 << 20;
    let db = open(arc(&fs), whole).expect("open");
    // Longer than what the compaction reads ahead.
    puts(&db, 0, 600, 0);
    db.flush().expect("flush");
    db.close().expect("close");
    let (name, mut bytes) = tables(&fs, dir()).into_iter().next().expect("a table");
    let last = b"value 599 of round 0";
    let at = bytes
        .windows(last.len())
        .position(|w| w == last)
        .expect("fixture: the last value");
    bytes[at] ^= 1;
    rewrite(&fs, &dir().join(&name), &bytes);

    let hook = HookFs::over(&fs);
    let db = open(hook.clone(), opts()).expect("open");
    let created = Arc::new(Mutex::new(Vec::new()));
    let c = Arc::clone(&created);
    hook.set_hook(move |ev| {
        if let Ev::Create(p) = ev {
            let name = p.file_name().and_then(|n| n.to_str()).expect("a name");
            c.lock().unwrap().push(name.to_owned());
        }
        Ok(())
    });
    let r = db.compact();
    assert!(matches!(r, Err(Error::Corruption(_))), "{r:?}");
    let created = created.lock().unwrap().clone();
    assert!(
        created.len() >= 2 && created.iter().all(|n| is_build(n)),
        "fixture: the outputs: {created:?}"
    );
    assert_eq!(builds(&fs), [""; 0]);
    assert_eq!(tables(&fs, dir()).into_keys().collect::<Vec<_>>(), [name]);
    db.put(b"z", b"1").expect("the store goes on");
    db.flush().expect("flush");
}
