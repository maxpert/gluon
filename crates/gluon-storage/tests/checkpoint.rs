//! Slice OPS-4 (`the design notes`): `Db::checkpoint`.
//!
//! Nothing here is timed or sampled: writes land in the middle of a
//! checkpoint because [`TapFs`] makes them from inside its file-system
//! calls, and a power loss or an I/O error strikes each operation in turn.
//! What a copy of every kind of table holds is tested on the golden stores
//! (`golden_stores.rs`, `a_checkpoint_of_every_store_holds_it`).

mod audit_util;
mod bg_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use audit_util::tree;
use bg_util::{Model, assert_db_eq, is_table, within};
use gluon_storage::db::{Background, CheckpointReport};
use gluon_storage::fs::{
    CrashKind, FileLock, Fs, ReadableFile, SimFs, SimOp, SimRng, StdFs, WritableFile,
};
use gluon_storage::verify::VerifyReport;
use gluon_storage::{Db, Error, Options, WriteBatch};
use verify_util::{PAGE, arc, fill, in_page, rot_in, show, state};

const SRC: &str = "/db";
const COPY: &str = "/copy";

fn src() -> &'static Path {
    Path::new(SRC)
}

fn copy() -> &'static Path {
    Path::new(COPY)
}

// ───────────────────────────── a store and its model ─────────────────────────────

fn opts(mode: Background) -> Options {
    let mut o = bg_util::base(mode);
    o.reserve_bytes = Some(0);
    o
}

fn open(fs: &Arc<dyn Fs>, dir: &Path, what: &str) -> Db {
    Db::open(Arc::clone(fs), dir, opts(Background::Manual))
        .unwrap_or_else(|e| panic!("{what}: open {}: {e}", dir.display()))
}

const KEYS: u64 = 40;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:03}").into_bytes()
}

fn keys() -> Vec<Vec<u8>> {
    (0..KEYS + 3).map(key).collect()
}

/// What a store holds, and what it held after each batch, by the batch's
/// last sequence number.
#[derive(Clone)]
struct Hist {
    model: Model,
    at: BTreeMap<u64, Model>,
    round: u64,
}

impl Hist {
    fn new(model: Model, round: u64) -> Hist {
        Hist {
            at: BTreeMap::from([(0, model.clone())]),
            model,
            round,
        }
    }

    /// One synced batch: eight puts, a delete, then a range delete.
    fn batch(&mut self, db: &Db) {
        let r = self.round;
        self.round += 1;
        let mut b = WriteBatch::new();
        for i in 0..8 {
            let k = key((r * 5 + i * 7) % KEYS);
            let v = fill(r << 8 | i, if i == 0 { 2_000 } else { 60 });
            b.put(&k, &v);
            self.model.insert(k, v);
        }
        let gone = key((r * 7) % KEYS);
        b.delete(&gone);
        self.model.remove(&gone);
        let (lo, hi) = (key((r * 11) % KEYS), key((r * 11) % KEYS + 3));
        b.delete_range(&lo, Some(&hi));
        self.model.retain(|k, _| *k < lo || *k >= hi);
        let seq = db.write(&b, true).expect("write");
        self.at.insert(seq, self.model.clone());
    }
}

/// Tables on two levels, one with a range delete, and a synced batch that
/// only the log holds.
fn fill_store(db: &Db, h: &mut Hist) {
    for _ in 0..3 {
        h.batch(db);
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    for _ in 0..2 {
        h.batch(db);
        db.flush().expect("flush");
    }
    h.batch(db);
    let tables = db.shape().tables;
    assert!(tables.len() == 2 && tables[0] == 2, "{tables:?}");
}

/// [`fill_store`]'s store, closed, on a file system of its own.
fn source() -> (SimFs, Hist) {
    let fs = SimFs::new();
    let mut h = Hist::new(Model::new(), 0);
    let db = open(&arc(&fs), src(), "source");
    fill_store(&db, &mut h);
    db.close().expect("close");
    (fs, h)
}

fn table_files(fs: &dyn Fs, dir: &Path) -> Vec<PathBuf> {
    let names = fs.list(dir).expect("list").into_iter();
    names.map(|n| dir.join(n)).filter(|p| is_table(p)).collect()
}

#[track_caller]
fn assert_clean(db: &Db, what: &str) -> VerifyReport {
    let r = verify_util::verify(db);
    assert!(r.is_clean() && r.bad.is_empty(), "{what}: {}", show(&r));
    r
}

/// The copy in `dir` opens read-only and for writing, verifies clean with
/// no file it does not need, and holds `want`.
#[track_caller]
fn check_copy(fs: &Arc<dyn Fs>, dir: &Path, want: &Model, what: &str) {
    // `SimFs` does not miss a `LOCK`; a read-only open on a real disk does.
    assert!(fs.exists(&dir.join("LOCK")), "{what}: no LOCK");
    for read_only in [true, false] {
        let what = format!("{what}: copy, read_only {read_only}");
        let mut o = opts(Background::Manual);
        o.read_only = read_only;
        let db = Db::open(Arc::clone(fs), dir, o).unwrap_or_else(|e| panic!("{what}: open: {e}"));
        assert_db_eq(&db, want, &keys(), &what);
        let r = assert_clean(&db, &what);
        let extra = r.lost.len() + r.orphans.len();
        assert_eq!(extra, 0, "{what}: {}", show(&r));
    }
}

/// `r` says what is in `dir`: call it before the copy is opened for writing.
#[track_caller]
fn check_report(fs: &Arc<dyn Fs>, dir: &Path, r: &CheckpointReport, linked: bool, what: &str) {
    let files = table_files(&**fs, dir);
    let bytes: u64 = files.iter().map(|p| fs.open(p).expect("open").len()).sum();
    let n = files.len() as u64;
    assert_eq!((r.tables, r.bytes), (n, bytes), "{what}: {r:?}");
    let want = if linked { (n, 0) } else { (0, n) };
    assert_eq!((r.files_linked, r.files_copied), want, "{what}: {r:?}");
    assert_eq!(state(fs, dir).last_seq, r.last_seq, "{what}: {r:?}");
}

/// From now on `fs` cannot link files, as across two file systems.
fn no_links(fs: &SimFs) {
    fs.fail_next(
        SimOp::Link,
        |_| true,
        io::ErrorKind::CrossesDevices,
        u64::MAX,
    );
}

// ───────────────────────────── a file system that calls back ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Create,
    Link,
    /// And how many bytes.
    Append(usize),
}

type Hook = Arc<dyn Fn(Op, &Path) -> io::Result<()> + Send + Sync>;

/// A [`SimFs`] that calls a hook before each [`Op`], on the thread that
/// does it and with no lock of its own held.
#[derive(Clone)]
struct TapFs {
    inner: SimFs,
    hook: Arc<RwLock<Option<Hook>>>,
}

impl fmt::Debug for TapFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TapFs")
    }
}

impl TapFs {
    fn new() -> TapFs {
        TapFs {
            inner: SimFs::new(),
            hook: Arc::default(),
        }
    }

    fn set(&self, h: Option<Hook>) {
        *self.hook.write().unwrap() = h;
    }

    fn call(&self, op: Op, path: &Path) -> io::Result<()> {
        let hook = self.hook.read().unwrap().clone();
        hook.map_or(Ok(()), |h| h(op, path))
    }
}

struct TapFile(Box<dyn WritableFile>, TapFs, PathBuf);

impl fmt::Debug for TapFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TapFile({})", self.2.display())
    }
}

impl WritableFile for TapFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.1.call(Op::Append(data.len()), &self.2)?;
        self.0.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.0.sync()
    }
    fn len(&self) -> u64 {
        self.0.len()
    }
}

impl Fs for TapFs {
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
        self.call(Op::Create, path)?;
        let f = self.inner.create(path)?;
        Ok(Box::new(TapFile(f, self.clone(), path.to_path_buf())))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.call(Op::Link, to)?;
        self.inner.hard_link(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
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
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn simulated(&self) -> bool {
        true
    }
}

// ───────────────────────────── contents ─────────────────────────────

/// Writes land after the checkpoint sealed the memtable and before it takes
/// its version, and again, with a full compaction that replaces every table
/// of that version, before it links or copies the first one. The copy holds
/// the store as it was after some batch, not before the last one that was
/// acknowledged when the call began. The writes of the second kind return
/// while the checkpoint is inside a file operation, so it holds no lock.
fn checkpoint_among_writes(links: bool) {
    let tap = TapFs::new();
    let fs: Arc<dyn Fs> = Arc::new(tap.clone());
    let db = Db::open(Arc::clone(&fs), src(), opts(Background::Threads)).expect("open");
    let db = Arc::new(db);
    let hist = Arc::new(Mutex::new(Hist::new(Model::new(), 0)));
    fill_store(&db, &mut hist.lock().unwrap());
    let acked = *hist.lock().unwrap().at.keys().last().unwrap();

    let sealed = Arc::new(AtomicBool::new(false));
    let copying = Arc::new(AtomicBool::new(false));
    let hook = {
        let (db, hist) = (Arc::clone(&db), Arc::clone(&hist));
        let (sealed, copying) = (Arc::clone(&sealed), Arc::clone(&copying));
        move |op: Op, path: &Path| {
            if !is_table(path) || matches!(op, Op::Append(_)) {
                return Ok(());
            }
            if path.starts_with(SRC) {
                if !sealed.swap(true, Ordering::SeqCst) {
                    hist.lock().unwrap().batch(&db);
                }
            } else if !copying.swap(true, Ordering::SeqCst) {
                let (db, hist) = (Arc::clone(&db), Arc::clone(&hist));
                let what = "writes and a compaction during the checkpoint";
                within(what, Duration::from_secs(30), move || {
                    hist.lock().unwrap().batch(&db);
                    db.compact_all().expect("compact_all");
                    hist.lock().unwrap().batch(&db);
                });
            }
            if op == Op::Link && !links {
                return Err(io::ErrorKind::CrossesDevices.into());
            }
            Ok(())
        }
    };
    tap.set(Some(Arc::new(hook)));
    let r = db.checkpoint(copy());
    tap.set(None);
    let what = format!("links {links}");
    let r = r.unwrap_or_else(|e| panic!("{what}: checkpoint: {e}"));
    let fired = (
        sealed.load(Ordering::SeqCst),
        copying.load(Ordering::SeqCst),
    );
    assert_eq!(fired, (true, true), "{what}: test bug: no write landed");

    let h = hist.lock().unwrap();
    assert!(r.last_seq >= acked, "{what}: {r:?} misses seq {acked}");
    let want = h.at.get(&r.last_seq);
    let want = want.unwrap_or_else(|| panic!("{what}: {r:?} ends inside a batch"));
    check_report(&fs, copy(), &r, links, &what);
    assert_eq!(
        state(&fs, copy()).identity,
        state(&fs, src()).identity,
        "{what}"
    );
    check_copy(&fs, copy(), want, &what);
    assert_db_eq(&db, &h.model, &keys(), &format!("{what}: source"));
    assert_clean(&db, &format!("{what}: source"));
}

#[test]
fn a_linked_checkpoint_among_writes_holds_a_prefix_of_them() {
    checkpoint_among_writes(true);
}

#[test]
fn a_copied_checkpoint_among_writes_holds_a_prefix_of_them() {
    checkpoint_among_writes(false);
}

#[test]
fn an_empty_store_has_an_empty_checkpoint() {
    let fs = arc(&SimFs::new());
    let db = open(&fs, src(), "source");
    let r = db.checkpoint(copy()).expect("checkpoint");
    assert_eq!((r.last_seq, r.tables), (0, 0), "{r:?}");
    check_copy(&fs, copy(), &Model::new(), "empty");
    let db = open(&fs, copy(), "empty");
    let mut h = Hist::new(Model::new(), 0);
    fill_store(&db, &mut h);
    assert_db_eq(&db, &h.model, &keys(), "the empty copy, written");
}

/// The recommendation for the slice's open question: refuse. The copy could
/// not verify clean, and in a rotation it would replace a good one.
#[test]
fn a_store_with_an_isolated_table_is_refused() {
    let (fs, h) = source();
    let bad = state(&arc(&fs), src()).levels[1][0].number;
    let name = format!("{bad:016x}.gtb");
    rot_in(&fs, &src().join(&name), in_page(0, 0, PAGE));
    let db = open(&arc(&fs), src(), "source");
    db.compact().expect_err("a compaction of a damaged table");
    let bad = db.verify().expect("verify").bad;
    assert_eq!(bad, std::slice::from_ref(&name));
    match db.checkpoint(copy()) {
        Err(Error::Corruption(m)) if m.contains(&name) => {}
        r => panic!("{r:?}, not a Corruption that names {name}"),
    }
    assert!(!fs.exists(copy()), "{:?}", fs.list(copy()));
    Hist::new(h.model, 50).batch(&db);
}

// ───────────────────────────── arguments ─────────────────────────────

#[test]
fn a_refused_call_touches_nothing() {
    let (fs, _) = source();
    for d in ["/there", "/there/dir"] {
        fs.create_dir(Path::new(d)).expect("create_dir");
    }
    drop(fs.create(Path::new("/there/file")).expect("create"));
    let db = open(&arc(&fs), src(), "source");
    let (ops, files) = (fs.mutating_ops(), tree(&fs, Path::new("/")));
    for d in [
        "/there/dir",
        "/there/file",
        "/none/copy",
        SRC,
        "/db/copy",
        "/db/wal/copy",
    ] {
        let r = db.checkpoint(Path::new(d));
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{d}: {r:?}");
    }
    drop(db);
    let mut o = opts(Background::Manual);
    o.read_only = true;
    let db = Db::open(arc(&fs), src(), o).expect("open");
    let r = db.checkpoint(copy());
    assert!(matches!(r, Err(Error::ReadOnly)), "read-only: {r:?}");
    assert_eq!(fs.mutating_ops(), ops);
    assert!(tree(&fs, Path::new("/")) == files && !fs.exists(copy()));
}

// ───────────────────────────── power loss ─────────────────────────────

/// Cuts the power at every operation of one checkpoint, then checks the
/// image a process crash leaves and those of a power loss that keeps each
/// subset of the pending directory operations.
///
/// In each the source holds everything, and the copy is absent, refuses to
/// open, or is complete, as it must be once the call returned `Ok`. Returns
/// the images where the copy is a directory without a file, which opens as
/// a new store.
fn cut_power_everywhere(links: bool) -> Vec<String> {
    let (base, h) = source();
    let mut empty = Vec::new();
    let mut seen = BTreeSet::new();
    for cut in 0.. {
        let fs = base.fork();
        fs.set_count_create_dir(true);
        if !links {
            no_links(&fs);
        }
        let db = open(&arc(&fs), src(), "source");
        fs.cut_power_after(cut);
        let r = db.checkpoint(copy());
        let finished = !fs.is_powered_off();
        fs.cut_power();
        drop(db);
        if finished && let Err(e) = &r {
            panic!("links {links}: checkpoint, power on: {e}");
        }

        let mut rng = SimRng::new(cut);
        let n = fs.pending_dir_ops().len();
        let mut images = vec![(
            "process crash".to_owned(),
            fs.crash(CrashKind::Process, &mut rng),
        )];
        assert!(n <= 12, "{n} pending entries: too many to try every subset");
        for keep in 0..1u32 << n {
            let image = fs.crash_keeping_dir_ops(|i| keep >> i & 1 == 1, &mut rng);
            images.push((format!("keeping entries {keep:#b} of {n}"), image));
        }
        for (how, image) in images {
            let what = format!("links {links}, power cut after {cut} operations, {how}");
            let made = image.exists(copy());
            let mut hash = DefaultHasher::new();
            (r.is_ok(), made, tree(&image, Path::new("/"))).hash(&mut hash);
            if !seen.insert(hash.finish()) {
                continue;
            }
            let db = open(&arc(&image.fork()), src(), &what);
            assert_db_eq(&db, &h.model, &keys(), &format!("{what}: source"));
            assert_clean(&db, &format!("{what}: source"));

            let opened = made.then(|| {
                let o = opts(Background::Manual);
                Db::open(arc(&image.fork()), copy(), o)
            });
            match opened {
                Some(Ok(_)) if tree(&image, copy()).is_empty() => empty.push(what.clone()),
                Some(Ok(_)) => {
                    check_copy(&arc(&image), copy(), &h.model, &what);
                    continue;
                }
                _ => {}
            }
            assert!(
                r.is_err(),
                "{what}: checkpoint returned Ok; the copy is lost"
            );
        }
        if finished {
            assert!(cut >= 10, "test bug: only {cut} operations");
            break;
        }
    }
    empty
}

#[test]
fn power_loss_at_every_operation_with_links() {
    cut_power_everywhere(true);
}

#[test]
fn power_loss_at_every_operation_with_copies() {
    cut_power_everywhere(false);
}

/// Cuts the power at every operation of the cleanup after a failed call.
/// The files that make a store of the directory go before its tables, so no
/// image opens as a new store but one with no file left.
#[test]
fn power_loss_while_a_failed_call_cleans_up() {
    let (base, h) = source();
    let start = |fs: &SimFs| {
        fs.set_count_create_dir(true);
        let install = |p: &Path| p == copy().join("CURRENT");
        fs.fail_next(SimOp::Rename, install, io::ErrorKind::Other, 1);
        open(&arc(fs), src(), "source")
    };
    // How many operations there are before the one that fails.
    let fs = base.fork();
    let db = start(&fs);
    let before = fs.mutating_ops();
    db.checkpoint(copy()).expect_err("the rename fails");
    let ops = fs.mutating_ops() - before;
    assert!(!fs.exists(copy()), "{:?}", fs.list(copy()));

    for cut in 0..=ops {
        let fs = base.fork();
        let db = start(&fs);
        fs.cut_power_after(cut);
        db.checkpoint(copy()).expect_err("the rename fails");
        fs.cut_power();
        drop(db);
        let mut rng = SimRng::new(cut);
        let n = fs.pending_dir_ops().len();
        assert!(n <= 12, "{n} pending entries: too many to try every subset");
        for keep in 0..1u32 << n {
            let image = fs.crash_keeping_dir_ops(|i| keep >> i & 1 == 1, &mut rng);
            let what = format!("power cut after {cut} operations, keeping {keep:#b} of {n}");
            if image.exists(copy()) && !tree(&image, copy()).is_empty() {
                let r = Db::open(arc(&image.fork()), copy(), opts(Background::Manual));
                let left = tree(&image, copy()).into_keys().collect::<Vec<_>>();
                assert!(r.is_err(), "{what}: {left:?} opens");
            }
            let db = open(&arc(&image), src(), &what);
            assert_db_eq(&db, &h.model, &keys(), &format!("{what}: source"));
        }
    }
}

// ───────────────────────────── I/O errors ─────────────────────────────

/// Fails each operation of one checkpoint in turn: any of them, once, or
/// the ones that take space, from there on, as a full disk does. The call
/// fails (a link that fails may be made a copy instead), nothing is left of
/// `dir`, the source takes writes, no memory stays charged, and the next
/// checkpoint succeeds. The memtable is empty, so that every operation is
/// the checkpoint's own and none is the flush's.
fn fail_everywhere(links: bool, full: bool) {
    let root = Path::new("/");
    let mut grow = vec![
        SimOp::Create,
        SimOp::CreateDir,
        SimOp::Link,
        SimOp::Append,
        SimOp::Flush,
    ];
    let kind = if full {
        io::ErrorKind::StorageFull
    } else {
        grow.extend([
            SimOp::Sync,
            SimOp::SyncFile,
            SimOp::SyncDir,
            SimOp::Rename,
            SimOp::Remove,
            SimOp::Read,
            SimOp::List,
            SimOp::Open,
        ]);
        io::ErrorKind::Other
    };
    let (base, h) = source();
    for at in 0.. {
        let fs = base.fork();
        let db = open(&arc(&fs), src(), "source");
        db.flush().expect("flush");
        let (names, memory) = (fs.list(root).expect("list"), db.memory_usage());
        let calls = Arc::new(AtomicU64::new(0));
        let hit: Arc<Mutex<Option<(SimOp, PathBuf)>>> = Arc::default();
        for &op in &grow {
            let (calls, hit) = (Arc::clone(&calls), Arc::clone(&hit));
            let strike = move |p: &Path| {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                let now = n == at || full && n > at;
                if now {
                    let mut hit = hit.lock().unwrap();
                    hit.get_or_insert_with(|| (op, p.to_path_buf()));
                }
                now
            };
            fs.fail_next(op, strike, kind, u64::MAX);
        }
        if !links {
            no_links(&fs);
        }
        let r = db.checkpoint(copy());
        fs.clear_faults();
        let hit = hit.lock().unwrap().take();
        let what = format!("links {links}, operation {at} fails: {hit:?}, {kind:?}");
        match (&r, &hit) {
            (Err(e), None) => panic!("{what}: checkpoint: {e}"),
            (Err(_), Some(_)) => {
                assert!(!fs.exists(copy()), "{what}: {:?}", fs.list(copy()));
                assert_eq!(fs.list(root).expect("list"), names, "{what}");
            }
            (Ok(_), None | Some((SimOp::Link, _))) => {
                check_copy(&arc(&fs.fork()), copy(), &h.model, &what);
            }
            (Ok(_), Some(_)) => panic!("{what}: checkpoint returned Ok"),
        }
        assert_eq!(db.memory_usage(), memory, "{what}");

        let mut h = h.clone();
        h.batch(&db);
        db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
        assert_db_eq(&db, &h.model, &keys(), &format!("{what}: source"));
        assert_clean(&db, &format!("{what}: source"));
        if r.is_err() {
            let again = db.checkpoint(copy());
            again.unwrap_or_else(|e| panic!("{what}: checkpoint again: {e}"));
            check_copy(&arc(&fs), copy(), &h.model, &format!("{what}: again"));
        }
        if hit.is_none() {
            assert!(at >= 5, "test bug: only {at} operations");
            break;
        }
    }
}

#[test]
fn an_error_at_every_operation_leaves_no_directory() {
    fail_everywhere(true, false);
    fail_everywhere(false, false);
}

#[test]
fn a_full_disk_at_every_operation_leaves_no_directory() {
    fail_everywhere(true, true);
    fail_everywhere(false, true);
}

/// A table file that is gone, or is not the length the manifest records, is
/// an error of the call that names it. The source is not poisoned.
#[test]
fn a_missing_or_short_table_fails_only_the_call() {
    for short in [false, true] {
        let (fs, _) = source();
        let db = open(&arc(&fs), src(), "source");
        // One table, below L0: the last flush here starts no compaction.
        db.compact_all().expect("compact_all");
        let path = table_files(&fs, src()).pop().expect("a table");
        fs.remove(&path).expect("remove");
        if short {
            fs.create(&path)
                .expect("create")
                .append(&[0; 100])
                .expect("append");
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        match db.checkpoint(copy()) {
            Err(Error::Corruption(m)) if m.contains(&name) => {}
            r => panic!("short {short}: {r:?}, not a Corruption that names {name}"),
        }
        assert!(!fs.exists(copy()), "{:?}", fs.list(copy()));
        db.put(b"key", b"value").expect("put");
        db.flush().expect("flush");
    }
}

// ───────────────────────────── what a checkpoint holds on to ─────────────────────────────

/// After a checkpoint, failed or not, a compaction deletes its inputs at
/// once and drops every old version: no table and no snapshot is held.
#[test]
fn no_table_or_snapshot_is_held_after_the_call() {
    let (fs, mut h) = source();
    let db = open(&arc(&fs), src(), "source");
    for fails in [true, false] {
        let what = format!("fails {fails}");
        if fails {
            let outside = |p: &Path| !p.starts_with(SRC);
            fs.fail_next(SimOp::Create, outside, io::ErrorKind::Other, 1);
        }
        let r = db.checkpoint(copy());
        assert_eq!((r.is_err(), fs.faults_fired()), (fails, 1), "{what}: {r:?}");
        h.batch(&db);
        h.batch(&db);
        db.compact_all().expect("compact_all");
        let shape = db.shape();
        let tables: usize = shape.tables.iter().sum();
        assert_eq!(table_files(&fs, src()).len(), tables, "{what}: {shape:?}");
        let entries: u64 = shape.entries.iter().sum();
        assert_eq!(entries, h.model.len() as u64, "{what}: {shape:?}");
    }
}

/// A copy is background I/O through the gate, by a buffer far smaller than
/// the table, charged to the budget while it is held.
#[test]
fn a_copy_is_gated_and_its_buffer_charged() {
    let tap = TapFs::new();
    let fs: Arc<dyn Fs> = Arc::new(tap.clone());
    let mut o = opts(Background::Manual);
    o.memtable_bytes = 8 << 20;
    let db = Arc::new(Db::open(Arc::clone(&fs), src(), o).expect("open"));
    for i in 0..60 {
        db.put(&key(i), &fill(i, 100_000)).expect("put");
    }
    db.flush().expect("flush");
    let table: u64 = db.shape().bytes.iter().sum();
    assert!(table > 4 << 20, "test bug: {table} B");

    let (idle, before) = (db.memory_usage(), db.io_stats());
    // The longest append, and the least charge beyond its append's length.
    let seen = Arc::new(Mutex::new((0, i64::MAX)));
    let hook = {
        let (db, seen) = (Arc::clone(&db), Arc::clone(&seen));
        move |op: Op, path: &Path| {
            match op {
                Op::Link => return Err(io::ErrorKind::CrossesDevices.into()),
                Op::Append(len) if is_table(path) => {
                    let held = db.memory_usage().background.live - idle.background.live;
                    let mut s = seen.lock().unwrap();
                    *s = (s.0.max(len), s.1.min(held as i64 - len as i64));
                }
                _ => {}
            }
            Ok(())
        }
    };
    tap.set(Some(Arc::new(hook)));
    let r = db.checkpoint(copy());
    tap.set(None);
    let r = r.expect("checkpoint");
    assert_eq!((r.files_copied, r.bytes), (1, table), "{r:?}");
    let (longest, spare) = *seen.lock().unwrap();
    assert!(longest > 0 && longest as u64 <= table / 2, "{longest} B");
    assert!(spare >= 0, "{} B not charged", -spare);
    assert_eq!(db.memory_usage(), idle);
    let after = db.io_stats();
    assert_eq!(after.fg.bytes, before.fg.bytes, "foreground I/O");
    let moved = after.bg.bytes - before.bg.bytes;
    assert!(moved >= 2 * table, "{moved} B of background I/O");
}

// ───────────────────────────── two stores ─────────────────────────────

fn remove_tree(fs: &dyn Fs, dir: &Path) {
    for n in fs.list(dir).expect("list") {
        let p = dir.join(n);
        if fs.remove(&p).is_err() {
            remove_tree(fs, &p);
        }
    }
    fs.remove_dir(dir).expect("remove_dir");
}

/// Two linked stores, each written, compacted and then deleted while the
/// other stays as it was. `linked` checks a table's two paths.
fn stores_are_independent(fs: Arc<dyn Fs>, root: &Path, linked: impl Fn(&Path, &Path)) {
    let (a, b, c) = (root.join("a"), root.join("b"), root.join("c"));
    let db = open(&fs, &a, "source");
    let mut ha = Hist::new(Model::new(), 0);
    fill_store(&db, &mut ha);
    let r = db.checkpoint(&b).expect("checkpoint");
    check_report(&fs, &b, &r, true, "b");
    for t in table_files(&*fs, &b) {
        linked(&a.join(t.file_name().unwrap()), &t);
    }

    // Each changes while the other is open.
    let mut hb = Hist::new(ha.model.clone(), 100);
    let copied = open(&fs, &b, "b");
    for (db, h) in [(&db, &mut ha), (&copied, &mut hb)] {
        h.batch(db);
        db.compact_all().expect("compact_all");
        h.batch(db);
    }
    assert!(ha.model != hb.model);
    for (db, h, what) in [(&db, &ha, "source"), (&copied, &hb, "b")] {
        assert_db_eq(db, &h.model, &keys(), what);
        assert_clean(db, what);
    }
    copied.close().expect("close");
    remove_tree(&*fs, &b);
    assert_db_eq(&db, &ha.model, &keys(), "source, b deleted");
    assert_clean(&db, "source, b deleted");

    db.checkpoint(&c).expect("checkpoint");
    db.close().expect("close");
    remove_tree(&*fs, &a);
    check_copy(&fs, &c, &ha.model, "c, source deleted");
}

#[test]
fn two_linked_stores_are_independent() {
    stores_are_independent(arc(&SimFs::new()), Path::new("/"), |_, _| {});
}

/// The same on a real disk, under `TMPDIR`, with real links and `LOCK`s.
#[test]
fn two_linked_stores_are_independent_on_a_real_disk() {
    use std::os::unix::fs::MetadataExt;
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    for (name, fs) in [
        ("std", Arc::new(StdFs) as Arc<dyn Fs>),
        ("uncached", StdFs::uncached()),
    ] {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("gluon-checkpoint-{name}-{pid}"));
        std::fs::create_dir_all(&root).expect("create_dir_all");
        let _temp = Temp(root.clone());
        stores_are_independent(fs, &root, |a, b| {
            let inode = |p: &Path| std::fs::metadata(p).expect("metadata").ino();
            assert_eq!(inode(a), inode(b), "{name}: {}", b.display());
        });
    }
}
