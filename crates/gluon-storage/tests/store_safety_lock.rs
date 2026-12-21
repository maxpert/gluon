//! Slice 026, acceptance 1: the store lock (DUR-1).
//!
//! - `Fs::lock` on `SimFs`: a registry of held paths, shared by clones,
//!   released when the guard drops, emptied by `SimFs::crash`.
//! - `Fs::lock` on `StdFs`: `<dir>/LOCK`, created if missing and never
//!   deleted; exclusive within this process and against a child process.
//! - `Db::open` of a store that is open (in this process, or in a child
//!   process for `StdFs`) is `Error::Busy` and changes no byte on disk.
//! - After `close`, after drop and after `SimFs::crash`, an open succeeds.
//! - Background workers still running (held in a flush while `close` waits
//!   for them) keep the lock.
//! - Open takes the lock before it reads anything.
//!
//! Readings these tests rely on (see the slice report):
//! - `Fs::lock(path)` takes the path of the lock file itself, and `Db::open`
//!   passes `<dir>/LOCK` (the doc of the `Fs::lock` stub says so).
//! - "Before open reads anything" allows step 1 (create the directories and
//!   sync them) before the lock: the lock file lives in `dir`. Every `list`,
//!   `open`, `exists`, `create`, `rename` and `remove` comes after it, and a
//!   `Busy` open issues none of them.
//! - The error `Fs::lock` returns for a held lock has no fixed kind here;
//!   only `Db::open`'s `Busy` is checked.

mod bg_util;
mod store_safety_util;

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{
    CrashKind, FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile,
};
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
        o.memtable_bytes = 4 << 10;
        o.wal_segment_bytes = 2 << 10;
        o.block_bytes = 256;
        o.table_bytes = 4 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 16 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 64 << 10;
        o.background = mode;
        o.max_imms = 2;
        o.l0_stop_trigger = 12;
        o
    }
}

fn sim_fs(sim: &SimFs) -> Arc<dyn Fs> {
    Arc::new(sim.clone())
}

fn is_busy<T: fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::Busy(_)))
}

/// Writes `n` random batches, flushing and compacting now and then, so the
/// store has tables in several levels, a WAL tail and an unflushed
/// memtable. Returns the model.
fn fill(db: &Db, rng: &mut SimRng, n: usize, m: &mut Model) {
    let u = universe();
    for i in 0..n {
        let (b, after) = rand_batch(rng, &u, m);
        db.write(&b, i % 7 == 0).unwrap();
        *m = after;
        if db.shape().imms > 0 {
            // Manual mode: keep the sealed memtables from stalling writes.
            while db.run_background_once().unwrap() {}
        }
        if i == n / 3 {
            db.flush().unwrap();
        }
        if i == n / 2 {
            db.flush().unwrap();
            db.compact().unwrap();
        }
    }
    if db.shape().imms > 0 {
        while db.run_background_once().unwrap() {}
    }
}

// ---------------------------------------------------------------------------
// Fs::lock on SimFs

#[test]
fn sim_lock_excludes_a_second_holder_until_the_guard_drops() {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    fs.create_dir_all(Path::new("/other")).unwrap();
    let p = dir().join("LOCK");
    let q = Path::new("/other/LOCK");

    let g = fs.lock(&p).expect("first lock");
    assert!(fs.lock(&p).is_err(), "a held lock was granted again");
    assert!(
        fs.clone().lock(&p).is_err(),
        "a clone shares the file system, so it shares its locks"
    );
    let as_dyn: Arc<dyn Fs> = Arc::new(fs.clone());
    assert!(as_dyn.lock(&p).is_err(), "through Arc<dyn Fs>");
    let h = fs.lock(q).expect("another path is another lock");
    drop(g);
    let g2 = fs.lock(&p).expect("the lock is free once its guard drops");
    assert!(fs.lock(q).is_err(), "the other lock is still held");
    drop(h);
    drop(g2);
    // Free again, any number of times.
    for _ in 0..3 {
        drop(fs.lock(&p).expect("relock"));
    }
}

#[test]
fn sim_crash_releases_every_lock() {
    for kind in [CrashKind::Process, CrashKind::PowerLoss] {
        let fs = SimFs::new();
        fs.create_dir_all(dir()).unwrap();
        fs.sync_dir(Path::new("/")).unwrap();
        let p = dir().join("LOCK");
        let old = fs.lock(&p).expect("lock");
        let img = fs.crash(kind, &mut SimRng::new(7));
        let new = img
            .lock(&p)
            .unwrap_or_else(|e| panic!("{kind:?}: a dead process holds no lock: {e}"));
        assert!(img.lock(&p).is_err(), "{kind:?}: the image's lock is held");
        // The dead process's guard dropping later releases nothing of the
        // image's.
        drop(old);
        assert!(
            img.lock(&p).is_err(),
            "{kind:?}: dropping a guard of the crashed file system released the image's lock"
        );
        drop(new);
        drop(img.lock(&p).expect("free after its guard drops"));
        // A crash of the image releases its locks too.
        let g = img.lock(&p).unwrap();
        let img2 = img.crash(CrashKind::Process, &mut SimRng::new(8));
        drop(img2.lock(&p).expect("crash of a crash image"));
        drop(g);
    }
}

// ---------------------------------------------------------------------------
// Fs::lock on StdFs

#[test]
fn std_lock_creates_the_file_and_excludes_in_this_process() {
    let t = TempDir::new("std-lock");
    let p = t.path().join("LOCK");
    assert!(!p.exists());
    let g = StdFs.lock(&p).expect("first lock");
    assert!(p.is_file(), "the lock file is created if missing");
    assert!(StdFs.lock(&p).is_err(), "a held lock was granted again");
    assert!(
        StdFs::uncached().lock(&p).is_err(),
        "the uncached StdFs locks the same file"
    );
    drop(g);
    assert!(p.is_file(), "the lock file is never deleted");
    let g = StdFs::uncached()
        .lock(&p)
        .expect("free once the guard drops");
    assert!(StdFs.lock(&p).is_err());
    drop(g);
    drop(StdFs.lock(&p).expect("free again"));
    assert!(p.is_file());
}

const CHILD_PATH: &str = "GLUON_026_CHILD_PATH";
const CHILD_EXPECT: &str = "GLUON_026_CHILD_EXPECT";

/// Child side of [`std_lock_excludes_a_child_process`]: tries `StdFs::lock`
/// on `$GLUON_026_CHILD_PATH` and checks the outcome against
/// `$GLUON_026_CHILD_EXPECT` (`busy` or `free`). Does nothing when run
/// without them.
#[test]
#[ignore = "child process of std_lock_excludes_a_child_process"]
fn child_fs_lock() {
    let (Ok(p), Ok(expect)) = (std::env::var(CHILD_PATH), std::env::var(CHILD_EXPECT)) else {
        return;
    };
    let r = StdFs.lock(Path::new(&p));
    match expect.as_str() {
        "busy" => assert!(r.is_err(), "child: the parent's lock on {p} was granted"),
        "free" => drop(r.unwrap_or_else(|e| panic!("child: lock on {p} refused: {e}"))),
        e => panic!("child: unknown expectation {e}"),
    }
}

#[test]
fn std_lock_excludes_a_child_process() {
    let t = TempDir::new("std-lock-child");
    let p = t.path().join("LOCK");
    let ps = p.to_str().unwrap();
    let g = StdFs.lock(&p).expect("parent lock");
    run_child("child_fs_lock", &[(CHILD_PATH, ps), (CHILD_EXPECT, "busy")]);
    drop(g);
    run_child("child_fs_lock", &[(CHILD_PATH, ps), (CHILD_EXPECT, "free")]);
    // The child's lock died with it.
    drop(StdFs.lock(&p).expect("free after the child exits"));
}

// ---------------------------------------------------------------------------
// Db::open on SimFs

/// A second open of a store that is open in this process is `Busy`, in
/// every background mode and whatever options it asks for, and changes no
/// byte of the store. The first `Db` keeps working; once it is closed an
/// open succeeds and sees every write.
#[test]
fn second_open_in_this_process_is_busy_and_touches_nothing() {
    for (i, mode) in [Background::Inline, Background::Manual, Background::Threads]
        .into_iter()
        .enumerate()
    {
        let ctx = format!("{mode:?}");
        let sim = SimFs::new();
        let fs = sim_fs(&sim);
        let mut rng = SimRng::new(0x26_0001 + i as u64);
        let db = Db::open(Arc::clone(&fs), dir(), opts(mode)).unwrap();
        let mut m = Model::new();
        fill(&db, &mut rng, 300, &mut m);
        db.sync_wal().unwrap();
        if mode == Background::Threads {
            // Let the workers finish what the writes started, so that the
            // tree below does not change under the test.
            db.flush().unwrap();
            db.compact().unwrap();
        }
        // Garbage that a second open's step 9 would act on: an
        // unreferenced table and a stale CURRENT.tmp.
        plant(&*fs, &dir().join(table_name(0x7fff_0000)), b"orphan");
        plant(&*fs, &dir().join("CURRENT.tmp"), b"stale");
        let before = tree(&*fs, dir());

        for o in [
            opts(mode),
            opts(Background::Inline),
            opts(Background::Manual),
            opts(Background::Threads),
        ] {
            let r = Db::open(Arc::clone(&fs), dir(), o);
            assert!(
                is_busy(&r),
                "{ctx}: second open of an open store: {:?}",
                r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
            );
            drop(r);
            let after = tree(&*fs, dir());
            assert!(
                after == before,
                "{ctx}: a Busy open changed the store: {}",
                tree_diff(&before, &after)
            );
        }

        // The first Db is unaffected.
        let u = universe();
        assert_db_eq(&db, &m, &u, &ctx);
        db.put(b"after-busy", b"1").unwrap();
        m.insert(b"after-busy".to_vec(), b"1".to_vec());
        db.close().unwrap();
        let db = Db::open(Arc::clone(&fs), dir(), opts(Background::Inline))
            .unwrap_or_else(|e| panic!("{ctx}: open after close: {e}"));
        assert_db_eq(&db, &m, &u, &format!("{ctx}: after close"));
    }
}

/// After `close`, and after a drop without `close`, an open succeeds; many
/// times in a row, in every mode.
#[test]
fn open_succeeds_after_close_and_after_drop() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let sim = SimFs::new();
        let fs = sim_fs(&sim);
        let mut m = Model::new();
        for round in 0..6u32 {
            let ctx = format!("{mode:?} round {round}");
            let db = Db::open(Arc::clone(&fs), dir(), opts(mode))
                .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            assert_db_eq(&db, &m, &universe(), &ctx);
            let k = format!("round{round}").into_bytes();
            db.write(
                &{
                    let mut b = gluon_storage::WriteBatch::new();
                    b.put(&k, b"v");
                    b
                },
                true,
            )
            .unwrap();
            m.insert(k, b"v".to_vec());
            if round % 2 == 0 {
                db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
            } else {
                drop(db);
            }
        }
    }
}

/// `SimFs::crash` releases the lock: the image opens while the `Db` of the
/// crashed file system is still alive, and that `Db`'s drop later does not
/// release the lock the new `Db` holds.
#[test]
fn open_succeeds_after_a_crash_while_the_old_db_lives() {
    for (i, end) in [End::Process, End::PowerLoss, End::ProcessThenPowerLoss]
        .into_iter()
        .enumerate()
    {
        for mode in [Background::Inline, Background::Threads] {
            let ctx = format!("{end:?} {mode:?}");
            let sim = SimFs::new();
            let mut rng = SimRng::new(0x26_0100 + i as u64);
            let old = Db::open(sim_fs(&sim), dir(), opts(mode)).unwrap();
            let mut m = Model::new();
            fill(&old, &mut rng, 150, &mut m);
            old.sync_wal().unwrap();
            let img = crash_image(&sim, end, &mut rng);
            let new = Db::open(sim_fs(&img), dir(), opts(mode))
                .unwrap_or_else(|e| panic!("{ctx}: open of the crash image: {e}"));
            assert_db_eq(&new, &m, &universe(), &ctx);
            assert!(
                is_busy(&Db::open(sim_fs(&img), dir(), opts(mode))),
                "{ctx}: the image's store is open, so a second open is Busy"
            );
            drop(old);
            assert!(
                is_busy(&Db::open(sim_fs(&img), dir(), opts(mode))),
                "{ctx}: dropping the crashed file system's Db released the new Db's lock"
            );
            new.close().unwrap();
            drop(
                Db::open(sim_fs(&img), dir(), opts(mode))
                    .unwrap_or_else(|e| panic!("{ctx}: open after close: {e}")),
            );
        }
    }
}

/// Background workers still running keep the lock: a flush is held in its
/// table create while `close` waits to join the workers; every open in that
/// window is `Busy`. Once the flush is released and `close` returns, an
/// open succeeds and sees every write.
#[test]
fn racing_open_is_busy_while_the_workers_still_run() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let o = {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = opts(Background::Threads);
        o.memtable_bytes = 2 << 10;
        o
    };
    let db = Db::open(hook.clone(), dir(), o.clone()).unwrap();
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        hook.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_table(p)
            {
                gate.pass();
            }
            Ok(())
        });
    }
    let mut m = Model::new();
    // Enough to seal one memtable (about a dozen entries each), not two: a
    // second seal could wait for the held flush.
    for i in 0..15u32 {
        let k = format!("k{i:03}").into_bytes();
        let v = vec![b'v'; 100];
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.sync_wal().unwrap();
    assert!(
        gate.wait_waiters(1, Duration::from_secs(30)),
        "the flush worker never reached its table create"
    );
    // Opens go to the SimFs directly: the hook would hold them too.
    let racing = || Db::open(sim_fs(&sim), dir(), opts(Background::Inline));
    assert!(is_busy(&racing()), "open while the workers run");

    let closer = thread::spawn(move || db.close());
    // `close` is now waiting for the held flush worker (or about to): the
    // workers still run, so the lock is still held. No assertion depends on
    // timing: every attempt must be Busy, however the threads interleave.
    for i in 0..50 {
        let r = racing();
        assert!(
            is_busy(&r),
            "open attempt {i} while close waits for a held worker: {:?}",
            r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
        );
        drop(r);
        thread::sleep(Duration::from_millis(2));
    }
    assert!(!closer.is_finished(), "close returned with a worker held");
    gate.open();
    closer.join().unwrap().expect("close");
    hook.clear_hook();
    let db = racing().expect("open after close");
    assert_db_eq(&db, &m, &[], "after close");
}

// ---------------------------------------------------------------------------
// Lock ordering: a recording Fs

/// An `Fs` over a `SimFs` that records each call (operation and path).
#[derive(Debug)]
struct RecFs {
    inner: SimFs,
    log: Arc<Mutex<Vec<(&'static str, PathBuf)>>>,
}

impl RecFs {
    fn new(inner: &SimFs) -> Arc<RecFs> {
        Arc::new(RecFs {
            inner: inner.clone(),
            log: Arc::new(Mutex::new(Vec::new())),
        })
    }
    fn push(&self, op: &'static str, p: &Path) {
        self.log.lock().unwrap().push((op, p.to_path_buf()));
    }
    fn take(&self) -> Vec<(&'static str, PathBuf)> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

impl Fs for RecFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.push("create_dir_all", path);
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.push("create", path);
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.push("open", path);
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.push("rename", from);
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.push("remove", path);
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.push("list", dir);
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.push("sync_dir", dir);
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.push("exists", path);
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.push("sync_file", path);
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.push("lock", path);
        self.inner.lock(path)
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.push("read_all", path);
        self.inner.read_all(path)
    }
}

/// Operations allowed before the lock: step 1 only.
fn before_lock_ok(op: &str) -> bool {
    matches!(op, "create_dir_all" | "sync_dir")
}

/// Open takes exactly one lock, on `<dir>/LOCK`, before it reads, creates,
/// renames or removes anything (so before step 9's garbage pass), on a new
/// store and on one with tables and garbage. A `Busy` open issues nothing
/// but step 1 and the lock attempt.
#[test]
fn open_takes_the_lock_before_reading_anything() {
    let sim = SimFs::new();
    let rec = RecFs::new(&sim);
    let mut rng = SimRng::new(0x26_0200);
    let mut m = Model::new();
    for round in 0..3 {
        let ctx = format!("round {round}");
        let db = Db::open(rec.clone(), dir(), opts(Background::Inline))
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let log = rec.take();
        let locks: Vec<usize> = log
            .iter()
            .enumerate()
            .filter(|(_, (op, _))| *op == "lock")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(locks.len(), 1, "{ctx}: open takes one lock: {log:?}");
        assert_eq!(
            log[locks[0]].1,
            dir().join("LOCK"),
            "{ctx}: the lock file is <dir>/LOCK"
        );
        for (op, p) in &log[..locks[0]] {
            assert!(
                before_lock_ok(op),
                "{ctx}: `{op} {}` before the lock: {log:?}",
                p.display()
            );
        }

        // A Busy open: step 1 and the lock attempt, nothing else.
        let r = Db::open(rec.clone(), dir(), opts(Background::Inline));
        assert!(is_busy(&r), "{ctx}: second open is Busy");
        drop(r);
        let log = rec.take();
        for (op, p) in &log {
            assert!(
                before_lock_ok(op) || *op == "lock",
                "{ctx}: a Busy open issued `{op} {}`: {log:?}",
                p.display()
            );
        }

        fill(&db, &mut rng, 120, &mut m);
        db.sync_wal().unwrap();
        db.close().unwrap();
        rec.take();
        plant(
            &sim,
            &dir().join(table_name(0x7fff_0000 + round)),
            b"orphan",
        );
        plant(&sim, &dir().join("CURRENT.tmp"), b"stale");
    }
}

// ---------------------------------------------------------------------------
// Db::open on StdFs

fn std_opts() -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = opts(Background::Inline);
        o.background = Background::Inline;
        o
    }
}

/// Fills a `StdFs` store, as [`fill`].
fn std_fill(db: &Db, seed: u64) -> Model {
    let mut m = Model::new();
    fill(db, &mut SimRng::new(seed), 200, &mut m);
    db.sync_wal().unwrap();
    m
}

#[test]
fn std_second_open_in_this_process_is_busy_and_touches_nothing() {
    for (name, fs) in [
        ("cached", Arc::new(StdFs) as Arc<dyn Fs>),
        ("uncached", StdFs::uncached()),
    ] {
        let t = TempDir::new(&format!("std-busy-{name}"));
        let d = t.path().join("store");
        let db = Db::open(Arc::clone(&fs), &d, std_opts()).unwrap();
        let m = std_fill(&db, 0x26_0300);
        assert!(d.join("LOCK").is_file(), "{name}: open creates <dir>/LOCK");
        plant(&*fs, &d.join(table_name(0x7fff_0000)), b"orphan");
        let before = tree(&*fs, &d);
        for mode in [Background::Inline, Background::Threads] {
            let r = Db::open(Arc::clone(&fs), &d, {
                // `Options` is `#[non_exhaustive]` (slice 028).
                let mut o = std_opts();
                o.background = mode;
                o
            });
            assert!(
                is_busy(&r),
                "{name}: second open: {:?}",
                r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
            );
            drop(r);
            let after = tree(&*fs, &d);
            assert!(
                after == before,
                "{name}: a Busy open changed the store: {}",
                tree_diff(&before, &after)
            );
        }
        assert_db_eq(&db, &m, &universe(), name);
        db.close().unwrap();
        assert!(
            d.join("LOCK").is_file(),
            "{name}: the lock file is never deleted"
        );
        let db = Db::open(Arc::clone(&fs), &d, std_opts())
            .unwrap_or_else(|e| panic!("{name}: open after close: {e}"));
        assert_db_eq(&db, &m, &universe(), &format!("{name}: reopened"));
        drop(db);
        let db = Db::open(Arc::clone(&fs), &d, std_opts())
            .unwrap_or_else(|e| panic!("{name}: open after drop: {e}"));
        drop(db);
        assert!(d.join("LOCK").is_file());
    }
}

const CHILD_DB: &str = "GLUON_026_CHILD_DB";

/// Child side of [`std_second_open_from_a_child_process_is_busy`]: opens
/// the store at `$GLUON_026_CHILD_DB` with `StdFs`. With
/// `$GLUON_026_CHILD_EXPECT=busy` the open must be `Busy` and change no
/// byte; with `free` it must succeed and read `child-key`. Does nothing when
/// run without them.
#[test]
#[ignore = "child process of std_second_open_from_a_child_process_is_busy"]
fn child_db_open() {
    let (Ok(d), Ok(expect)) = (std::env::var(CHILD_DB), std::env::var(CHILD_EXPECT)) else {
        return;
    };
    let d = PathBuf::from(d);
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let before = tree(&*fs, &d);
    let r = Db::open(Arc::clone(&fs), &d, std_opts());
    match expect.as_str() {
        "busy" => {
            assert!(
                is_busy(&r),
                "child: open of a store the parent holds: {:?}",
                r.as_ref().map(|_| "Ok").map_err(|e| e.to_string())
            );
            drop(r);
            let after = tree(&*fs, &d);
            assert!(
                after == before,
                "child: a Busy open changed the store: {}",
                tree_diff(&before, &after)
            );
        }
        "free" => {
            let db = r.unwrap_or_else(|e| panic!("child: open after the parent closed: {e}"));
            assert_eq!(
                db.get(b"child-key").unwrap().as_deref(),
                Some(&b"parent"[..])
            );
            db.close().unwrap();
        }
        e => panic!("child: unknown expectation {e}"),
    }
}

#[test]
fn std_second_open_from_a_child_process_is_busy() {
    let t = TempDir::new("std-busy-child");
    let d = t.path().join("store");
    let ds = d.to_str().unwrap();
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&fs), &d, std_opts()).unwrap();
    let mut m = std_fill(&db, 0x26_0400);
    db.put(b"child-key", b"parent").unwrap();
    m.insert(b"child-key".to_vec(), b"parent".to_vec());
    db.sync_wal().unwrap();
    run_child("child_db_open", &[(CHILD_DB, ds), (CHILD_EXPECT, "busy")]);
    // The parent's store is intact and writable.
    assert_db_eq(&db, &m, &universe(), "parent, after the child's Busy open");
    db.put(b"after-child", b"1").unwrap();
    m.insert(b"after-child".to_vec(), b"1".to_vec());
    db.close().unwrap();
    run_child("child_db_open", &[(CHILD_DB, ds), (CHILD_EXPECT, "free")]);
    let db = Db::open(Arc::clone(&fs), &d, std_opts()).unwrap();
    assert_db_eq(&db, &m, &universe(), "parent, reopened");
}
