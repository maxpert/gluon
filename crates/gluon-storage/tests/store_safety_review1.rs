//! Slice 026, review 1 regressions.
//!
//! - **F1.** Unreferenced tables go to `<dir>/lost/`. A plain
//!   `lost+found` in the store directory (an ext4 mount root has one, owned
//!   by root with mode 0700) is never listed, read or changed: open succeeds
//!   with it unreadable, with or without a stray table to move.
//! - **F2.** The tables a `RemoveTable` edit of the recovered manifest names
//!   are deleted, and an open that dies deleting them leaves them in place
//!   for the next open, which never loses them. Slice 030 (durability audit
//!   F1) moved the deletes after step 8: they now follow the install of the
//!   new manifest (`CURRENT` renamed, directory synced), and a directory
//!   sync follows them.
//! - **F3/F4.** The exact operation sequence of a move: create the
//!   `lost/` directory, `sync_dir(dir)`, per table `sync_file` then
//!   `rename`, `sync_dir(lost)`, `sync_dir(dir)`.
//! - **F5.** Table numbers in `lost/` at or above `u64::MAX / 2` do not
//!   count toward `next_file`: they stay inert instead of overflowing the
//!   counter and blocking every open.

mod store_safety_util;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::manifest::recover;
use gluon_storage::{Db, Options};
use store_safety_util::*;

fn opts() -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.wal_segment_bytes = 1 << 20;
        o.block_bytes = 256;
        o.table_bytes = 3 << 10;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = Background::Manual;
        o
    }
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

// ---------------------------------------------------------------------------
// A recording Fs with remove modes

/// Every remove passes through.
const PASS: u8 = 0;
/// Removes of tables are skipped and report success (deferred forever).
const SKIP_TABLES: u8 = 1;
/// Every remove fails.
const FAIL: u8 = 2;

type Log = Vec<(&'static str, PathBuf, Option<PathBuf>)>;

/// An `Fs` over a `SimFs` that records each call (operation, path, and a
/// rename's target) and applies a remove mode.
#[derive(Debug)]
struct RecFs {
    inner: SimFs,
    mode: AtomicU8,
    log: Mutex<Log>,
}

impl RecFs {
    fn new(inner: &SimFs) -> Arc<RecFs> {
        Arc::new(RecFs {
            inner: inner.clone(),
            mode: AtomicU8::new(PASS),
            log: Mutex::new(Vec::new()),
        })
    }
    fn push(&self, op: &'static str, p: &Path, q: Option<&Path>) {
        self.log
            .lock()
            .unwrap()
            .push((op, p.to_path_buf(), q.map(Path::to_path_buf)));
    }
    fn take(&self) -> Log {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
    fn set_mode(&self, m: u8) {
        self.mode.store(m, Ordering::SeqCst);
    }
}

impl Fs for RecFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.push("create_dir_all", path, None);
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.push("create", path, None);
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.push("open", path, None);
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.push("rename", from, Some(to));
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.push("remove", path, None);
        match self.mode.load(Ordering::SeqCst) {
            SKIP_TABLES if is_table(path) => Ok(()),
            FAIL => Err(io::Error::other("planted remove failure")),
            _ => self.inner.remove(path),
        }
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.push("list", dir, None);
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.push("sync_dir", dir, None);
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.push("exists", path, None);
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.push("sync_file", path, None);
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.push("lock", path, None);
        self.inner.lock(path)
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.push("read_all", path, None);
        self.inner.read_all(path)
    }
}

/// A closed store with tables; returns the model.
fn build(fs: &Arc<dyn Fs>, d: &Path, seed: u64) -> Model {
    let mut rng = SimRng::new(seed);
    let u = universe();
    let mut m = Model::new();
    let db = Db::open(Arc::clone(fs), d, opts()).unwrap();
    for round in 0..3 {
        for _ in 0..40 {
            let (b, after) = rand_batch(&mut rng, &u, &m);
            db.write(&b, false).unwrap();
            m = after;
        }
        db.flush().unwrap();
        if round == 1 {
            db.compact().unwrap();
        }
    }
    db.put(b"tail", b"in the WAL").unwrap();
    m.insert(b"tail".to_vec(), b"in the WAL".to_vec());
    db.close().unwrap();
    m
}

// ---------------------------------------------------------------------------
// F1: a plain lost+found is never touched

#[cfg(unix)]
fn plain_lost_found_untouched(stray: bool) {
    use std::os::unix::fs::PermissionsExt;
    let ctx = if stray { "with a stray" } else { "no stray" };
    let t = TempDir::new(&format!("plain-lf-{stray}"));
    let d = t.path().join("store");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let m = build(&fs, &d, 0x26_9000);
    // What an ext4 mount root holds: a lost+found nobody else may read. One
    // file in it, named as a table, before its mode is cut to nothing.
    let plain = d.join("lost+found");
    std::fs::create_dir(&plain).unwrap();
    std::fs::write(plain.join(table_name(1)), b"fsck's, not ours").unwrap();
    std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o000)).unwrap();
    let sname = table_name(0x7fff_0000);
    if stray {
        plant(&*fs, &d.join(&sname), b"stray");
    }

    let r = Db::open(Arc::clone(&fs), &d, opts());
    let mode = std::fs::metadata(&plain).unwrap().permissions().mode() & 0o7777;
    // Restore access before any assertion, so the scratch directory can go.
    std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o755)).unwrap();
    let db = r.unwrap_or_else(|e| panic!("{ctx}: open beside an unreadable lost+found: {e}"));
    assert_eq!(mode, 0o000, "{ctx}: the plain lost+found's mode changed");
    let names: Vec<String> = std::fs::read_dir(&plain)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![table_name(1)],
        "{ctx}: plain lost+found content"
    );
    assert_eq!(
        std::fs::read(plain.join(table_name(1))).unwrap(),
        b"fsck's, not ours",
        "{ctx}"
    );
    if stray {
        assert_eq!(db.lost_files(), vec![sname.clone()], "{ctx}");
        assert_eq!(
            lost_found_files(&*fs, &d).get(&sname).map(Vec::as_slice),
            Some(&b"stray"[..]),
            "{ctx}: the stray goes to the store's own lost/"
        );
        assert!(!d.join(&sname).exists(), "{ctx}");
    } else {
        assert!(db.lost_files().is_empty(), "{ctx}");
        assert!(!d.join(LOST_DIR).exists(), "{ctx}: nothing to move");
    }
    assert_db_eq(&db, &m, &universe(), ctx);
}

#[cfg(unix)]
#[test]
fn plain_lost_found_is_never_touched_std() {
    plain_lost_found_untouched(false);
}

#[cfg(unix)]
#[test]
fn plain_lost_found_is_never_touched_with_a_stray_std() {
    plain_lost_found_untouched(true);
}

// ---------------------------------------------------------------------------
// F2: the RemoveTable proof survives an open that dies deleting

/// The reviewer's repro: three L0 tables compacted while input removals
/// are skipped; a reopen with every remove failing; then a normal reopen.
/// The inputs are deleted, not moved to `lost/`.
#[test]
fn remove_table_proof_survives_an_open_that_dies_deleting() {
    let sim = SimFs::new();
    let rec = RecFs::new(&sim);
    let fs: Arc<dyn Fs> = rec.clone();
    let d = Path::new("/db");
    let mut rng = SimRng::new(0x26_9100);
    let u = universe();
    let mut m = Model::new();

    rec.set_mode(SKIP_TABLES);
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    for _ in 0..3 {
        for _ in 0..40 {
            let (b, after) = rand_batch(&mut rng, &u, &m);
            db.write(&b, false).unwrap();
            m = after;
        }
        db.flush().unwrap();
    }
    let inputs: Vec<u64> = recover(&fs, d).unwrap().levels[0]
        .iter()
        .map(|t| t.number)
        .collect();
    assert_eq!(inputs.len(), 3);
    db.compact().unwrap();
    db.close().unwrap();
    let present = tables(&*fs, d);
    for n in &inputs {
        assert!(
            present.contains_key(&table_name(*n)),
            "input {n} kept on disk"
        );
    }

    rec.set_mode(FAIL);
    assert!(
        Db::open(Arc::clone(&fs), d, opts()).is_err(),
        "an open whose deletes fail fails"
    );

    rec.set_mode(PASS);
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    assert!(
        db.lost_files().is_empty(),
        "inputs named by RemoveTable were moved to lost/: {:?}",
        db.lost_files()
    );
    let after = tables(&*fs, d);
    let lf = lost_found_files(&*fs, d);
    for n in &inputs {
        let name = table_name(*n);
        assert!(!after.contains_key(&name), "input {n} still in the store");
        assert!(!lf.contains_key(&name), "input {n} moved to lost/");
    }
    assert_db_eq(&db, &m, &u, "after the normal reopen");
}

/// The deletes of provably dead tables come only after the new manifest is
/// installed: `CURRENT` renamed, then `sync_dir(dir)`, then the removes,
/// then another `sync_dir(dir)`. Slice 030 (durability audit F1) reversed
/// slice 026's order, which deleted them before the new manifest.
#[test]
fn dead_tables_are_deleted_after_the_new_manifest() {
    let sim = SimFs::new();
    let rec = RecFs::new(&sim);
    let fs: Arc<dyn Fs> = rec.clone();
    let d = Path::new("/db");
    rec.set_mode(SKIP_TABLES);
    build(&fs, d, 0x26_9200);
    rec.set_mode(PASS);
    rec.take();
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    let log = rec.take();
    let removes: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, (op, p, _))| *op == "remove" && is_table(p))
        .map(|(i, _)| i)
        .collect();
    assert!(!removes.is_empty(), "the compaction left inputs: {log:?}");
    let current = d.join("CURRENT");
    let installed = log
        .iter()
        .position(|(op, _, to)| *op == "rename" && to.as_deref() == Some(current.as_path()))
        .expect("open installs CURRENT");
    let first_remove = removes[0];
    let last_remove = *removes.last().unwrap();
    assert!(
        installed < first_remove,
        "a dead table removed before CURRENT was renamed: {log:?}"
    );
    assert!(
        log[installed..first_remove]
            .iter()
            .any(|(op, p, _)| *op == "sync_dir" && p == d),
        "no sync_dir(dir) between CURRENT's rename and the removes: {log:?}"
    );
    assert!(
        log[last_remove..]
            .iter()
            .any(|(op, p, _)| *op == "sync_dir" && p == d),
        "no sync_dir(dir) after the removes: {log:?}"
    );
    drop(db);
}

// ---------------------------------------------------------------------------
// F3/F4: the exact sequence of a move

fn quiet_ops(log: &Log) -> Vec<(&'static str, PathBuf, Option<PathBuf>)> {
    log.iter()
        .filter(|(op, _, _)| !matches!(*op, "list" | "exists" | "open" | "read_all"))
        .cloned()
        .collect()
}

#[test]
fn a_move_is_exactly_create_sync_then_file_sync_rename_then_both_syncs() {
    let sim = SimFs::new();
    let rec = RecFs::new(&sim);
    let fs: Arc<dyn Fs> = rec.clone();
    let d = Path::new("/db");
    let m = build(&fs, d, 0x26_9300);
    let q = d.join(LOST_DIR);

    // An open with nothing to move touches no `lost/` directory.
    rec.take();
    drop(Db::open(Arc::clone(&fs), d, opts()).unwrap());
    let log = rec.take();
    assert!(
        !log.iter()
            .any(|(op, p, _)| *op != "list" && (p == &q || p.starts_with(&q))),
        "an open with nothing to move touched lost/: {log:?}"
    );

    let strays = [table_name(0x7fff_0000), table_name(0x7fff_0001)];
    for s in &strays {
        plant(&*fs, &d.join(s), s.as_bytes());
    }
    rec.take();
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    let log = quiet_ops(&rec.take());
    let start = log
        .iter()
        .position(|(op, p, _)| *op == "create_dir_all" && p == &q)
        .unwrap_or_else(|| panic!("no lost/ created: {log:?}"));
    let mut want: Log = vec![
        ("create_dir_all", q.clone(), None),
        ("sync_dir", d.to_path_buf(), None),
    ];
    for s in &strays {
        want.push(("sync_file", d.join(s), None));
        want.push(("rename", d.join(s), Some(q.join(s))));
    }
    want.push(("sync_dir", q.clone(), None));
    want.push(("sync_dir", d.to_path_buf(), None));
    let got = log.get(start..start + want.len()).unwrap_or(&log[start..]);
    assert_eq!(got, &want[..], "the move sequence; whole log: {log:?}");
    // Nothing else of the open renames, syncs a table, or touches the
    // `lost/`.
    for (i, (op, p, to)) in log.iter().enumerate() {
        if (start..start + want.len()).contains(&i) {
            continue;
        }
        let moves_a_table =
            *op == "rename" && (is_table(p) || to.as_ref().is_some_and(|t| t.starts_with(&q)));
        assert!(
            !moves_a_table && !(*op == "sync_file" && is_table(p)) && !p.starts_with(&q),
            "`{op} {}` outside the move sequence: {log:?}",
            p.display()
        );
    }
    assert_eq!(db.lost_files(), strays.to_vec());
    assert_db_eq(&db, &m, &universe(), "after the move");
}

// ---------------------------------------------------------------------------
// F5: huge numbers in lost/ are inert

fn huge_numbers_inert(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let mut m = build(&fs, d, 0x26_9400);
    let q = d.join(LOST_DIR);
    let planted = [
        (table_name(u64::MAX), b"max".to_vec()),
        (format!("{}.1", table_name(u64::MAX / 2)), b"half".to_vec()),
        (table_name(u64::MAX / 2 + 1), b"above half".to_vec()),
    ];
    for (n, b) in &planted {
        plant(&*fs, &q.join(n), b);
    }
    let want_lf = lost_found_files(&*fs, d);
    for round in 0..2 {
        let db = Db::open(Arc::clone(&fs), d, opts())
            .unwrap_or_else(|e| panic!("{ctx}: round {round}: open: {e}"));
        assert!(db.lost_files().is_empty(), "{ctx}");
        let k = format!("r{round}").into_bytes();
        db.put(&k, b"v").unwrap();
        m.insert(k, b"v".to_vec());
        db.flush().unwrap();
        db.compact().unwrap();
        assert_db_eq(&db, &m, &universe(), ctx);
        db.close().unwrap();
        let next = recover(&fs, d).unwrap().next_file;
        assert!(
            next < 1 << 32,
            "{ctx}: round {round}: next_file {next:#x} counted a huge number in lost/"
        );
        assert_eq!(lost_found_files(&*fs, d), want_lf, "{ctx}: round {round}");
    }
}

#[test]
fn huge_numbers_in_lost_are_inert_sim() {
    huge_numbers_inert(Arc::new(SimFs::new()), Path::new("/db"), "SimFs");
}

#[test]
fn huge_numbers_in_lost_are_inert_std() {
    let t = TempDir::new("huge-numbers");
    huge_numbers_inert(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}
