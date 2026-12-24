//! `RESERVE` takes its disk space without writing it.
//!
//! - `SimFs` counts a preallocated range as bytes held, as one operation.
//! - An open that creates or grows `RESERVE` appends nothing to it.
//! - A file system without preallocation gets the zeros written.
//! - Out of space, the open succeeds without the reserve; any other error
//!   fails it. Neither leaves a partial file.
//! - A power cut at every operation of the creation, then an open: the reserve
//!   is whole.
//! - On the real file system under `$TMPDIR` the blocks are allocated. The
//!   tests that say so need a file system that reports the blocks a file
//!   holds and does not compress zeros (APFS, ext4, XFS, tmpfs; not ZFS).
//!
//! Seeds: `GLUON_AUDIT_SEEDS`, `GLUON_AUDIT_SEED=n` replays one.

mod audit_util;
mod full_disk_util;

use std::fmt;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use full_disk_util::*;
use gluon_storage::fs::{
    CrashKind, FileLock, Fs, ReadableFile, SimFs, SimOp, SimRng, StdFs, WritableFile,
};
use gluon_storage::{Db, Options};

/// A reserve over several of the 1 MiB chunks the fallback writes.
const BIG_R: u64 = (2 << 20) + 4096;
/// A shorter reserve that an open grows.
const OLD: u64 = R / 4;

fn is_reserve(p: &Path) -> bool {
    is_reserve_file(dir(), p)
}

/// A closed store without a reserve, with acknowledged writes; `planted`
/// puts a durable `RESERVE` of that many zeros beside it.
fn store(planted: Option<u64>) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 50, 100);
    db.close().unwrap();
    if let Some(len) = planted {
        let mut f = fs.create(&reserve_path()).unwrap();
        f.append(&vec![0u8; len as usize]).unwrap();
        f.sync().unwrap();
        fs.sync_dir(dir()).unwrap();
    }
    (fs, m)
}

// ---------------------------------------------------------------------------
// SimFs

#[test]
fn sim_preallocated_space_is_held_in_one_operation() {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs.set_capacity(Some(10_000));
    let p = dir().join("f");
    let mut f = fs.create(&p).unwrap();
    let before = fs.mutating_ops();
    f.preallocate(8_000).unwrap();
    assert_eq!(fs.mutating_ops() - before, 1);
    assert_eq!((f.len(), fs.used_bytes()), (8_000, 8_000));
    assert_eq!(fs.read_all(&p).unwrap(), vec![0u8; 8_000]);

    // Other files only get what is left.
    let mut g = fs.create(&dir().join("g")).unwrap();
    let e = g.append(&[1; 2_001]).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::StorageFull);
    let e = g.preallocate(2_001).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::StorageFull);
    assert_eq!(
        fs.full_rejections_on(SimOp::Preallocate, &dir().join("g")),
        1
    );
    assert_eq!(fs.used_bytes(), 8_000, "a failed call takes nothing");
    g.preallocate(2_000).unwrap();
    assert_eq!(fs.used_bytes(), 10_000);

    // Durable only once synced.
    fs.sync_dir(dir()).unwrap();
    let mut rng = SimRng::new(1);
    let short = (0..20)
        .filter(|_| {
            let img = fs.fork().crash(CrashKind::PowerLoss, &mut rng);
            img.read_all(&p).unwrap().len() < 8_000
        })
        .count();
    assert!(short > 0, "an unsynced preallocation never got lost");
    f.sync().unwrap();
    for _ in 0..20 {
        let img = fs.fork().crash(CrashKind::PowerLoss, &mut rng);
        assert_eq!(img.read_all(&p).unwrap(), vec![0u8; 8_000]);
    }

    // Only a file without bytes; a later append goes after the space.
    let e = f.preallocate(10).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    fs.set_capacity(None);
    f.append(b"x").unwrap();
    f.sync().unwrap();
    assert_eq!(fs.read_all(&p).unwrap()[7_999..], [0, b'x']);
}

// ---------------------------------------------------------------------------
// What an open does to RESERVE

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Create(PathBuf),
    Preallocate(PathBuf, u64),
    Sync(PathBuf),
    Rename(PathBuf, PathBuf),
    SyncDir(PathBuf),
}

/// Forwards every call, `preallocate` included. Records the calls that
/// matter for the order on disk, and counts the bytes appended.
#[derive(Clone)]
struct LogFs {
    inner: Arc<dyn Fs>,
    calls: Arc<Mutex<Vec<Call>>>,
    appended: Arc<AtomicU64>,
}

impl fmt::Debug for LogFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LogFs").finish_non_exhaustive()
    }
}

impl LogFs {
    fn new(inner: Arc<dyn Fs>) -> LogFs {
        LogFs {
            inner,
            calls: Arc::default(),
            appended: Arc::default(),
        }
    }
    fn log(&self, c: Call) {
        self.calls.lock().unwrap().push(c);
    }
    /// The calls from the first one that names a reserve file on.
    fn reserve_calls(&self) -> Vec<Call> {
        let calls = self.calls.lock().unwrap();
        let first = calls
            .iter()
            .position(|c| matches!(c, Call::Create(p) if is_reserve(p)))
            .expect("the open created no reserve file");
        calls[first..].to_vec()
    }
    fn appended(&self) -> u64 {
        self.appended.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
struct LogFile {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    fs: LogFs,
}

impl WritableFile for LogFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.fs
            .appended
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.fs.log(Call::Sync(self.path.clone()));
        self.inner.sync()
    }
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        self.fs.log(Call::Preallocate(self.path.clone(), len));
        self.inner.preallocate(len)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for LogFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.log(Call::Create(path.to_path_buf()));
        Ok(Box::new(LogFile {
            inner: self.inner.create(path)?,
            path: path.to_path_buf(),
            fs: self.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.log(Call::Rename(from.to_path_buf(), to.to_path_buf()));
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.log(Call::SyncDir(dir.to_path_buf()));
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
    fn simulated(&self) -> bool {
        self.inner.simulated()
    }
}

/// A new store with the default options takes 256 MiB and writes less than
/// 1 MiB in all. The file is created, preallocated and synced, then the
/// directory is synced, and that is the last thing the open does.
#[test]
fn a_new_store_reserves_its_space_without_writing_it() {
    let sim = SimFs::new();
    let fs = LogFs::new(Arc::new(sim.clone()));
    let db = Db::open(Arc::new(fs.clone()), dir(), Options::default()).unwrap();
    let want = default_reserve(&Options::default());
    assert_eq!(want, 256 << 20);
    assert!(!db.recovery_report().reserve_missing);
    assert!(sim.used_bytes() >= want);
    assert!(
        fs.appended() < 1 << 20,
        "the open wrote {} B",
        fs.appended()
    );
    let res = reserve_path();
    assert_eq!(
        fs.reserve_calls(),
        [
            Call::Create(res.clone()),
            Call::Preallocate(res.clone(), want),
            Call::Sync(res),
            Call::SyncDir(dir().to_path_buf()),
        ]
    );
}

/// Growing goes through `RESERVE.tmp`, preallocated and synced before the
/// rename.
#[test]
fn a_grown_reserve_is_preallocated_too() {
    let (sim, m) = store(Some(OLD));
    let fs = LogFs::new(Arc::new(sim.clone()));
    let db = open_on(Arc::new(fs.clone()), opts(BIG_R)).unwrap();
    let (tmp, res) = (reserve_tmp_path(), reserve_path());
    assert_eq!(
        fs.reserve_calls(),
        [
            Call::Create(tmp.clone()),
            Call::Preallocate(tmp.clone(), BIG_R),
            Call::Sync(tmp.clone()),
            Call::Rename(tmp, res),
            Call::SyncDir(dir().to_path_buf()),
        ]
    );
    assert!(fs.appended() < 1 << 20);
    reserve_is_full_size(&sim, BIG_R).unwrap();
    check_acked(&db, &m, None).unwrap();
}

/// Where preallocation is not supported, the zeros are written.
#[test]
fn without_preallocation_the_zeros_are_written() {
    for planted in [None, Some(OLD)] {
        let (sim, m) = store(planted);
        let fs = LogFs::new(Arc::new(sim.clone()));
        sim.fail_next(
            SimOp::Preallocate,
            is_reserve,
            io::ErrorKind::Unsupported,
            1,
        );
        let db = open_on(Arc::new(fs.clone()), opts(BIG_R)).unwrap();
        assert_eq!(sim.faults_fired(), 1, "the open never preallocated");
        assert!(!db.recovery_report().reserve_missing);
        assert!(fs.appended() >= BIG_R, "wrote {} B", fs.appended());
        let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(3));
        reserve_is_full_size(&img, BIG_R).unwrap();
        drop(db);
        let db = open(&img, opts(BIG_R)).unwrap();
        check_acked(&db, &m, None).unwrap();
    }
}

/// Out of space, by the capacity: the open succeeds, says so, and leaves
/// nothing of the new file, even when the file system took part of the
/// space first (short writes on). The next open with room makes it whole.
#[test]
fn out_of_space_the_open_succeeds_without_a_new_reserve() {
    for planted in [None, Some(OLD)] {
        for partial in [false, true] {
            let ctx = format!("planted {planted:?}, partial {partial}");
            let (fs, m) = store(planted);
            fs.set_short_writes(partial.then_some(5));
            // Room for what the open itself writes, not for the reserve.
            fs.set_capacity(Some(fs.used_bytes() + (1 << 20)));
            let db = open(&fs, opts(BIG_R)).unwrap_or_else(|e| panic!("{ctx}: {e:?}"));
            let written = if planted.is_some() {
                reserve_tmp_path()
            } else {
                reserve_path()
            };
            assert_eq!(
                fs.full_rejections_on(SimOp::Preallocate, &written),
                1,
                "{ctx}: the preallocation found space"
            );
            let rep = db.recovery_report();
            assert!(
                rep.reserve_missing && !rep.reserve_released,
                "{ctx}: {rep:?}"
            );
            let left: Vec<String> = planted.iter().map(|_| RESERVE_NAME.into()).collect();
            assert_eq!(reserve_files(&fs), left, "{ctx}");
            if let Some(old) = planted {
                reserve_is_full_size(&fs, old).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            }
            check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            drop(db);
            fs.set_capacity(None);
            let db = open(&fs, opts(BIG_R)).unwrap();
            assert!(!db.recovery_report().reserve_missing, "{ctx}");
            reserve_is_full_size(&fs, BIG_R).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        }
    }
}

/// Any other error of the call fails the open, with the file removed; it is
/// not taken for "not supported".
#[test]
fn another_error_fails_the_open() {
    let (fs, m) = store(None);
    fs.fail_next(
        SimOp::Preallocate,
        is_reserve,
        io::ErrorKind::PermissionDenied,
        1,
    );
    assert!(open(&fs, opts(BIG_R)).is_err());
    assert_eq!(fs.faults_fired(), 1);
    assert_eq!(reserve_files(&fs), Vec::<String>::new());
    let db = open(&fs, opts(BIG_R)).unwrap();
    reserve_is_full_size(&fs, BIG_R).unwrap();
    check_acked(&db, &m, None).unwrap();
}

// ---------------------------------------------------------------------------
// Power loss

/// Cuts the power at every operation of an open that makes the reserve (a
/// new store, an existing one, a shorter reserve), with and without
/// preallocation. After the cut an open succeeds, the reserve is whole, and
/// it is still whole after one more power loss.
#[test]
fn a_power_cut_at_every_operation_leaves_a_store_that_makes_it_whole() {
    let o = opts(BIG_R);
    let cases = [
        ("new store", (SimFs::new(), Model::new())),
        ("no reserve", store(None)),
        ("short reserve", store(Some(OLD))),
    ];
    for_each_seed("reserve_prealloc_sweep", 5, |seed| {
        let mut rng = SimRng::new(seed ^ 0xA110C);
        for (what, (base, m)) in &cases {
            for supported in [true, false] {
                let start = || {
                    let fs = base.fork();
                    fs.set_partial_process_writes(true);
                    if !supported {
                        fs.fail_next(
                            SimOp::Preallocate,
                            is_reserve,
                            io::ErrorKind::Unsupported,
                            1,
                        );
                    }
                    fs
                };
                // A fork carries no armed fault, so the dry run arms its own.
                let dry = start();
                let before = dry.mutating_ops();
                open(&dry, o.clone()).unwrap();
                let total = dry.mutating_ops() - before;
                assert!(total > 0);
                for n in 0..total {
                    for kind in [CrashKind::PowerLoss, CrashKind::Process] {
                        let ctx =
                            format!("{what}, supported {supported}, cut {n}/{total} {kind:?}");
                        let fs = start();
                        fs.cut_power_after(n);
                        let _ = open(&fs, o.clone());
                        assert!(fs.is_powered_off(), "{ctx}: the cut did not land");
                        let img = fs.crash(kind, &mut rng);
                        let db = open(&img, o.clone()).unwrap_or_else(|e| panic!("{ctx}: {e:?}"));
                        reserve_is_full_size(&img, BIG_R).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                        assert_eq!(reserve_files(&img), [RESERVE_NAME], "{ctx}");
                        check_acked(&db, m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                        drop(db);
                        if kind == CrashKind::PowerLoss {
                            let img = img.crash(kind, &mut rng);
                            reserve_is_full_size(&img, BIG_R)
                                .unwrap_or_else(|e| panic!("{ctx}, then power loss: {e}"));
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// The real file system

/// A directory under `$TMPDIR`, removed on drop.
struct Tmp(PathBuf);

impl Tmp {
    fn new(name: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("gluon-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The length of `p` and the bytes of disk it holds.
fn len_and_held(p: &Path) -> (u64, u64) {
    let md = std::fs::metadata(p).unwrap();
    (md.len(), md.blocks() * 512)
}

#[test]
fn a_real_store_holds_the_blocks_of_its_reserve() {
    const LEN: u64 = 32 << 20;
    let t = Tmp::new("reserve-real");
    let d = t.0.join("db");
    let res = d.join(RESERVE_NAME);
    // Created, grown, then shrunk.
    for len in [LEN, 2 * LEN, LEN / 2] {
        let fs = LogFs::new(Arc::new(StdFs));
        let db = Db::open(Arc::new(fs.clone()), &d, opts(len)).unwrap();
        db.put(b"k", b"v").unwrap();
        db.close().unwrap();
        let (l, held) = len_and_held(&res);
        assert_eq!(l, len);
        assert!(held >= len, "RESERVE holds {held} B of {len}");
        assert!(!d.join(RESERVE_TMP).exists());
        eprintln!("reserve of {len} B: the open appended {} B", fs.appended());
        // macOS preallocates on both APFS and HFS+.
        if cfg!(target_os = "macos") {
            assert!(fs.appended() < 1 << 20, "wrote {} B", fs.appended());
        }
    }
    // An open that finds it whole leaves the file alone.
    let ino = std::fs::metadata(&res).unwrap().ino();
    let db = Db::open(Arc::new(StdFs), &d, opts(LEN / 2)).unwrap();
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
    drop(db);
    assert_eq!(std::fs::metadata(&res).unwrap().ino(), ino);
}

/// The call itself: the space is there, the bytes read as zeros, and an
/// append goes after them. Where it is not supported the file is still
/// empty.
#[test]
fn a_real_file_is_preallocated_or_left_empty() {
    const LEN: u64 = (8 << 20) + 5;
    let t = Tmp::new("prealloc-real");
    let p = t.0.join("f");
    let mut f = StdFs.create(&p).unwrap();
    match f.preallocate(LEN) {
        Ok(()) => {
            f.sync().unwrap();
            let (l, held) = len_and_held(&p);
            assert_eq!((l, f.len()), (LEN, LEN));
            assert!(held >= LEN, "{held} B held of {LEN}");
            f.append(b"end").unwrap();
            f.sync().unwrap();
            let b = std::fs::read(&p).unwrap();
            assert_eq!(b.len() as u64, LEN + 3);
            assert!(b[..LEN as usize].iter().all(|&x| x == 0));
            assert_eq!(&b[LEN as usize..], b"end");
            let e = f.preallocate(1).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
        }
        Err(e) => {
            eprintln!("not supported here: {e}");
            assert_eq!(e.kind(), io::ErrorKind::Unsupported);
            assert_eq!(std::fs::metadata(&p).unwrap().len(), 0);
            assert_eq!(f.len(), 0);
        }
    }
}

/// More than the disk holds is `StorageFull`, and takes nothing. macOS only:
/// there the call is all or nothing, while Linux may fill the disk before it
/// fails.
#[cfg(target_os = "macos")]
#[test]
fn a_real_preallocation_past_the_free_space_is_storage_full() {
    let t = Tmp::new("prealloc-full");
    let p = t.0.join("f");
    let mut f = StdFs.create(&p).unwrap();
    let e = f.preallocate(1 << 50).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::StorageFull, "{e}");
    assert_eq!(len_and_held(&p), (0, 0));
}
