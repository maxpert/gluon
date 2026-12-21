//! Shared helpers for slice 032 (`the design notes`), a
//! full disk never leaves the store unopenable: options, the acknowledged
//! model, the `RESERVE` checks, the zero-mutation check of a read-only open,
//! and [`RecFs`], an `Fs` that records every mutating call.
//!
//! The full-disk scenario itself ([`fill_disk`], [`shrink_filler`],
//! [`free_disk`]) lives in `tests/audit_util`, which the crash harnesses
//! share.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, Error, Options};

#[allow(unused_imports)]
pub use crate::audit_util::{
    RESERVE_TMP, disk_filled, fill_disk, filler_len, free_disk, is_no_space, is_reserve_file,
    panic_text, seeds, shrink_filler, tree, tree_diff,
};

pub const DIR: &str = "/db";
pub const RESERVE_NAME: &str = "RESERVE";

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

pub fn reserve_path() -> PathBuf {
    dir().join(RESERVE_NAME)
}

/// The spec's default size of `RESERVE`: `2 × wal_segment_bytes + 2 ×
/// memtable_bytes`.
pub fn default_reserve(o: &Options) -> u64 {
    2 * o.wal_segment_bytes + 2 * o.memtable_bytes as u64
}

/// The reserve an open of `o` keeps: `reserve_bytes`, or the formula when
/// it is `None` (the default).
pub fn reserve_of(o: &Options) -> u64 {
    o.reserve_bytes.unwrap_or_else(|| default_reserve(o))
}

/// Small options, synced writes, nothing flushes on its own in a short
/// test; `reserve_bytes = Some(reserve)` (`Some(0)` disables it).
pub fn opts(reserve: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 10;
    o.wal_segment_bytes = 64 << 10;
    o.table_bytes = 64 << 10;
    o.sync_writes = true;
    o.reserve_bytes = Some(reserve);
    o
}

/// The default reserve of [`opts`]: 256 KiB.
pub const R: u64 = 256 << 10;

pub fn read_only(mut o: Options) -> Options {
    o.read_only = true;
    o
}

pub fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), dir(), o)
}

pub fn open_on(fs: Arc<dyn Fs>, o: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, dir(), o)
}

pub fn key(prefix: &str, i: u64) -> Vec<u8> {
    format!("{prefix}{i:06}").into_bytes()
}

pub fn value(prefix: &str, i: u64, len: usize) -> Vec<u8> {
    let mut v = format!("{prefix}/{i}/").into_bytes();
    v.resize(len, b'v');
    v
}

/// Synced puts of `n` keys, all acknowledged.
pub fn put_acked(db: &Db, m: &mut Model, prefix: &str, n: u64, len: usize) {
    for i in 0..n {
        let (k, v) = (key(prefix, i), value(prefix, i, len));
        db.write(&batch(&k, &v), true)
            .unwrap_or_else(|e| panic!("put {prefix}{i} with space left: {e}"));
        m.insert(k, v);
    }
}

pub fn batch(k: &[u8], v: &[u8]) -> gluon_storage::WriteBatch {
    let mut b = gluon_storage::WriteBatch::new();
    b.put(k, v);
    b
}

/// Synced puts of new keys until one fails; returns the failed write (it
/// may or may not be recovered) and its error. Panics after `limit` acked
/// puts.
pub fn put_until_full(
    db: &Db,
    m: &mut Model,
    prefix: &str,
    limit: u64,
) -> ((Vec<u8>, Vec<u8>), Error) {
    for i in 0..limit {
        let (k, v) = (key(prefix, i), value(prefix, i, 100));
        match db.write(&batch(&k, &v), true) {
            Ok(_) => {
                m.insert(k, v);
            }
            Err(e) => return ((k, v), e),
        }
    }
    panic!("{limit} synced puts never ran out of space");
}

/// Every acknowledged key reads its value, and a full scan shows exactly
/// the model, plus `maybe` (a write that failed, which may have landed).
pub fn check_acked(db: &Db, m: &Model, maybe: Option<&(Vec<u8>, Vec<u8>)>) -> Result<(), String> {
    for (k, v) in m {
        let g = db
            .get(k)
            .map_err(|e| format!("get {}: {e}", k.escape_ascii()))?;
        if g.as_ref() != Some(v) {
            return Err(format!(
                "acknowledged key {} reads {:?} B, want {} B",
                k.escape_ascii(),
                g.map(|g| g.len()),
                v.len()
            ));
        }
    }
    let got: Model = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?
        .into_iter()
        .collect();
    if &got == m {
        return Ok(());
    }
    if let Some((k, v)) = maybe {
        let mut with = m.clone();
        with.insert(k.clone(), v.clone());
        if got == with {
            return Ok(());
        }
    }
    Err(format!(
        "full scan shows {} keys, the acknowledged model {} (extra: {:?}; missing: {:?})",
        got.len(),
        m.len(),
        got.keys()
            .filter(|k| !m.contains_key(*k))
            .take(4)
            .map(|k| k.escape_ascii().to_string())
            .collect::<Vec<_>>(),
        m.keys()
            .filter(|k| !got.contains_key(*k))
            .take(4)
            .map(|k| k.escape_ascii().to_string())
            .collect::<Vec<_>>()
    ))
}

// ---------------------------------------------------------------------------
// RESERVE

/// `RESERVE`'s bytes, if it exists.
pub fn reserve_bytes_on(fs: &SimFs) -> Option<Vec<u8>> {
    fs.read_all(&reserve_path()).ok()
}

/// `RESERVE` is exactly `r` zero bytes.
pub fn reserve_is_full_size(fs: &SimFs, r: u64) -> Result<(), String> {
    match reserve_bytes_on(fs) {
        None => Err(format!("RESERVE is missing (want {r} zero bytes)")),
        Some(b) if b.len() as u64 != r => {
            Err(format!("RESERVE holds {} B, want exactly {r}", b.len()))
        }
        Some(b) if b.iter().any(|&x| x != 0) => Err("RESERVE holds a non-zero byte".into()),
        Some(_) => Ok(()),
    }
}

/// `RESERVE` is either absent or exactly `r` zero bytes, never partial.
/// Strict: it does not know the report. After an open, which may keep a
/// partial `RESERVE` it reports missing (review round 2, L2), check with
/// [`reserve_matches_report`] instead.
pub fn reserve_absent_or_full(fs: &SimFs, r: u64) -> Result<(), String> {
    match reserve_bytes_on(fs) {
        None => Ok(()),
        Some(_) => reserve_is_full_size(fs, r),
    }
}

/// The open's report agrees with the file (review round 2, L2): after a
/// successful read-write open with `reserve_bytes = r > 0`, `RESERVE` is
/// ([`reserve_agrees`]):
///
/// - exactly `r` zero bytes, and the report does not say `reserve_missing`;
/// - absent, and the report says `reserve_missing`; or
/// - partial (zeros, more than 0 and fewer than `r` bytes), and the report
///   says `reserve_missing`: an open that could not grow it for lack of
///   space keeps it (`RESERVE.tmp` is removed, the old file stays), for
///   example the partial file an earlier open's in-place write left when
///   it was cut after one or two 1 MiB chunks.
pub fn reserve_matches_report(fs: &SimFs, db: &Db, r: u64) -> Result<(), String> {
    reserve_agrees(fs, r, db.recovery_report().reserve_missing)
}

/// [`reserve_matches_report`]'s check, given the report's
/// `reserve_missing`.
pub fn reserve_agrees(fs: &SimFs, r: u64, missing: bool) -> Result<(), String> {
    let Some(b) = reserve_bytes_on(fs) else {
        if missing {
            return Ok(());
        }
        return Err("RESERVE is absent, but the report does not say reserve_missing".into());
    };
    let len = b.len() as u64;
    if b.iter().any(|&x| x != 0) {
        return Err(format!("RESERVE ({len} B) holds a non-zero byte"));
    }
    match (len, missing) {
        (l, false) if l == r => Ok(()),
        (l, true) if l == r => Err(format!(
            "RESERVE is full size ({r} B), but the report says reserve_missing"
        )),
        (l, true) if l > 0 && l < r => Ok(()),
        (l, true) => Err(format!(
            "RESERVE is {l} B with reserve_missing; want absent, or partial \
             (more than 0 and fewer than {r} B)"
        )),
        (l, false) => Err(format!(
            "RESERVE holds {l} B, want exactly {r} (the report does not say reserve_missing)"
        )),
    }
}

// ---------------------------------------------------------------------------
// Paths and the zero-mutation check

/// Every entry under `root`, files and directories, recursively.
pub fn paths(fs: &dyn Fs, root: &Path) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(names) = fs.list(&d) else { continue };
        for n in names {
            let p = d.join(&n);
            if fs.list(&p).is_ok() {
                stack.push(p.clone());
            }
            out.insert(p);
        }
    }
    out
}

/// What a read-only open may not change: the mutating-op count (with
/// directory creation counted), every file's bytes, every entry.
#[derive(Debug, Clone)]
pub struct Untouched {
    ops: u64,
    files: BTreeMap<PathBuf, Vec<u8>>,
    entries: BTreeSet<PathBuf>,
}

impl Untouched {
    /// Takes the snapshot, and turns on counted directory creation on `fs`
    /// so that a new directory is a mutating op.
    pub fn take(fs: &SimFs) -> Untouched {
        fs.set_count_create_dir(true);
        Untouched {
            ops: fs.mutating_ops(),
            files: tree(fs, Path::new("/")),
            entries: paths(fs, Path::new("/")),
        }
    }

    /// `None` if nothing changed; otherwise what did.
    pub fn changed(&self, fs: &SimFs) -> Option<String> {
        let mut d = Vec::new();
        let ops = fs.mutating_ops();
        if ops != self.ops {
            d.push(format!("{} mutating ops", ops - self.ops));
        }
        if let Some(t) = tree_diff(&self.files, &tree(fs, Path::new("/"))) {
            d.push(format!("files: {t}"));
        }
        let now = paths(fs, Path::new("/"));
        let added: Vec<_> = now.difference(&self.entries).collect();
        let gone: Vec<_> = self.entries.difference(&now).collect();
        if !added.is_empty() || !gone.is_empty() {
            d.push(format!("entries added {added:?}, removed {gone:?}"));
        }
        (!d.is_empty()).then(|| d.join("; "))
    }
}

/// Runs `f` on `fs` and checks it changed nothing ([`Untouched`]).
pub fn without_mutation<T>(fs: &SimFs, f: impl FnOnce(&SimFs) -> T) -> Result<T, (T, String)> {
    let before = Untouched::take(fs);
    let t = f(fs);
    match before.changed(fs) {
        None => Ok(t),
        Some(why) => Err((t, why)),
    }
}

/// Every key/value pair the store shows, by a full scan.
pub fn visible(db: &Db) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    db.scan(b"", None, usize::MAX)
}

// ---------------------------------------------------------------------------
// Seeds

/// Runs `f` for every seed (`GLUON_AUDIT_SEEDS`, default `default`;
/// `GLUON_AUDIT_SEED` replays one); a failure names its seed.
pub fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_AUDIT_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

/// Runs `f` on every case and panics once at the end, with every case that
/// failed, so that one failing case does not hide the others.
pub fn every_case<C>(test: &str, cases: impl IntoIterator<Item = C>, f: impl Fn(C)) {
    let mut failed = Vec::new();
    for c in cases {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(c))) {
            failed.push(panic_text(&*p));
        }
    }
    assert!(
        failed.is_empty(),
        "{test}: {} case(s) failed:\n- {}",
        failed.len(),
        failed.join("\n- ")
    );
}

// ---------------------------------------------------------------------------
// RecFs: records every mutating call

/// A mutating call that succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rec {
    CreateDir(PathBuf),
    RemoveDir(PathBuf),
    Create(PathBuf),
    /// An append: its length, and whether every byte was zero.
    Append(PathBuf, usize, bool),
    Flush(PathBuf),
    Sync(PathBuf),
    SyncFile(PathBuf),
    SyncDir(PathBuf),
    Rename(PathBuf, PathBuf),
    Remove(PathBuf),
}

impl Rec {
    /// Whether the call names `p` (either side of a rename).
    pub fn touches(&self, p: &Path) -> bool {
        match self {
            Rec::Rename(a, b) => a == p || b == p,
            Rec::CreateDir(q)
            | Rec::RemoveDir(q)
            | Rec::Create(q)
            | Rec::Append(q, ..)
            | Rec::Flush(q)
            | Rec::Sync(q)
            | Rec::SyncFile(q)
            | Rec::SyncDir(q)
            | Rec::Remove(q) => q == p,
        }
    }
}

/// An `Fs` over a [`SimFs`] that records every mutating call that
/// succeeded, in order.
#[derive(Clone)]
pub struct RecFs {
    pub sim: SimFs,
    log: Arc<Mutex<Vec<Rec>>>,
}

impl fmt::Debug for RecFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecFs").finish_non_exhaustive()
    }
}

impl RecFs {
    pub fn new(sim: SimFs) -> RecFs {
        RecFs {
            sim,
            log: Arc::default(),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    pub fn take(&self) -> Vec<Rec> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn rec<T>(&self, r: io::Result<T>, what: impl FnOnce() -> Rec) -> io::Result<T> {
        if r.is_ok() {
            self.log.lock().unwrap().push(what());
        }
        r
    }
}

struct RecWritable {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    log: Arc<Mutex<Vec<Rec>>>,
}

impl fmt::Debug for RecWritable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecWritable")
            .field("path", &self.path)
            .finish()
    }
}

impl RecWritable {
    fn rec(&self, r: io::Result<()>, what: Rec) -> io::Result<()> {
        if r.is_ok() {
            self.log.lock().unwrap().push(what);
        }
        r
    }
}

impl WritableFile for RecWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let r = self.inner.append(data);
        let zero = data.iter().all(|&b| b == 0);
        self.rec(r, Rec::Append(self.path.clone(), data.len(), zero))
    }
    fn flush(&mut self) -> io::Result<()> {
        let r = self.inner.flush();
        self.rec(r, Rec::Flush(self.path.clone()))
    }
    fn sync(&mut self) -> io::Result<()> {
        let r = self.inner.sync();
        self.rec(r, Rec::Sync(self.path.clone()))
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for RecFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let existed = self.sim.exists(path);
        let r = self.sim.create_dir_all(path);
        if existed {
            return r;
        }
        self.rec(r, || Rec::CreateDir(path.to_path_buf()))
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        let r = self.sim.create_dir(path);
        self.rec(r, || Rec::CreateDir(path.to_path_buf()))
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        let r = self.sim.remove_dir(path);
        self.rec(r, || Rec::RemoveDir(path.to_path_buf()))
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let f = self.sim.create(path)?;
        self.log
            .lock()
            .unwrap()
            .push(Rec::Create(path.to_path_buf()));
        Ok(Box::new(RecWritable {
            inner: f,
            path: path.to_path_buf(),
            log: self.log.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.sim.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let r = self.sim.rename(from, to);
        self.rec(r, || Rec::Rename(from.to_path_buf(), to.to_path_buf()))
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        let r = self.sim.remove(path);
        self.rec(r, || Rec::Remove(path.to_path_buf()))
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.sim.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        let r = self.sim.sync_dir(dir);
        self.rec(r, || Rec::SyncDir(dir.to_path_buf()))
    }
    fn exists(&self, path: &Path) -> bool {
        self.sim.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        let r = self.sim.sync_file(path);
        self.rec(r, || Rec::SyncFile(path.to_path_buf()))
    }
    fn nonce(&self) -> u64 {
        self.sim.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock(path)
    }
    // Review round 1, finding 6: forwarded explicitly, so that a read-only
    // open through this wrapper never falls back to `lock`, which may
    // create the lock file.
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock_existing(path)
    }
}

// ---------------------------------------------------------------------------
// Fwd: forwards every call, with an optional rename hook

/// A rename hook of [`Fwd`]: called instead of the inner rename, with the
/// inner file system.
pub type RenameHook = dyn Fn(&dyn Fs, &Path, &Path) -> io::Result<()> + Send + Sync;

/// An `Fs` that forwards every call to `inner`, `lock_existing` included
/// (review round 1, finding 6), except that `rename` goes through `hook`
/// when there is one.
#[derive(Clone)]
pub struct Fwd {
    pub inner: Arc<dyn Fs>,
    pub hook: Option<Arc<RenameHook>>,
}

impl fmt::Debug for Fwd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fwd")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl Fs for Fwd {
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
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        match &self.hook {
            Some(h) => h(&*self.inner, from, to),
            None => self.inner.rename(from, to),
        }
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
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.inner.read_all(path)
    }
}

/// `dir/RESERVE.tmp`, the file an open grows `RESERVE` through (review
/// round 1, maintainer ruling 1).
pub fn reserve_tmp_path() -> PathBuf {
    dir().join(RESERVE_TMP)
}

/// Review round 1, finding 8: the old reserve's bytes are still held, that
/// is, `RESERVE` exists, is at least `old` bytes long, and holds only
/// zeros.
pub fn old_reserve_held(fs: &SimFs, old: u64) -> Result<(), String> {
    match reserve_bytes_on(fs) {
        None => Err(format!(
            "RESERVE is gone; the old one ({old} B) must be held until the new one is in place"
        )),
        Some(b) if (b.len() as u64) < old => Err(format!(
            "RESERVE is {} B, shorter than the old one ({old} B)",
            b.len()
        )),
        Some(b) if b.iter().any(|&x| x != 0) => Err("RESERVE holds a non-zero byte".into()),
        Some(_) => Ok(()),
    }
}

/// The files directly in `dir` on `fs` that are reserve files
/// ([`is_reserve_file`]): `RESERVE` and `RESERVE.tmp`.
pub fn reserve_files(fs: &SimFs) -> Vec<String> {
    fs.list(dir())
        .unwrap_or_default()
        .into_iter()
        .filter(|n| is_reserve_file(dir(), &dir().join(n)))
        .filter(|n| fs.list(&dir().join(n)).is_err())
        .collect()
}
