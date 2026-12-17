//! Shared support for slice 059's review 1 regression tests
//! (`the design notes` §8: M1, M2, L2, L3):
//! [`WatchFs`], a test-side `Fs` wrapper that sees every read a verify
//! makes, with the I/O class of the thread that made it
//! (`fs::gate::current_class`), and samples the store's background charge
//! (`Db::memory_usage().background.live`) before and after each read.
//!
//! # What "peak charge" means here
//!
//! The ledger's background peak is not readable after open, so the tests
//! sample the live background charge at the entry and the exit of every
//! read the verify makes (no `src/` hook). A verify charges what it holds
//! before it reads into it (or, for a decoded index, before the reads that
//! use it), so every charge that covers bytes a read fills, or a structure
//! the next reads are checked against, is seen. A charge set and released
//! with no read in between is not; no test here needs one.
//!
//! The verify runs on the calling thread (`Background::Inline`, no writer
//! running), so every sample is of the verify's own charges plus the
//! background charge held before it ([`Observed::base`]).
//!
//! `named.rs` beside this file holds the regression tests the review 1
//! canaries plant bugs under (`tests/verify_canary_review1.rs`). It also
//! needs `verify_util`, so a test file that uses it includes it with
//! `#[path = "verify_mem_util/named.rs"] mod review1_named;`.

#![allow(dead_code)]

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gluon_storage::Db;
use gluon_storage::fs::control::IoClass;
use gluon_storage::fs::gate::current_class;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, IoClock, ReadableFile, WritableFile};
use gluon_storage::verify::VerifyReport;

/// One read a verify made.
#[derive(Debug, Clone)]
pub struct Read {
    pub path: PathBuf,
    /// The I/O class of the thread that made it.
    pub class: IoClass,
    pub offset: u64,
    pub len: u64,
}

/// What [`WatchFs`] saw during one call ([`Watch::during`]).
#[derive(Debug, Clone)]
pub struct Observed {
    /// The background charge just before the call.
    pub base: u64,
    /// The largest background charge sampled during the call (at least
    /// `base`).
    pub peak: u64,
    /// The background charge just after the call.
    pub after: u64,
    /// Every read during the call, in order.
    pub reads: Vec<Read>,
}

impl Observed {
    /// The most the call charged above what was charged before it.
    pub fn delta(&self) -> u64 {
        self.peak.saturating_sub(self.base)
    }

    /// The bytes read from files whose path `pred` accepts.
    pub fn bytes_read(&self, pred: impl Fn(&Path) -> bool) -> u64 {
        self.reads
            .iter()
            .filter(|r| pred(&r.path))
            .map(|r| r.len)
            .sum()
    }

    /// The reads of class `c` from files `pred` accepts.
    pub fn reads_of(&self, c: IoClass, pred: impl Fn(&Path) -> bool) -> usize {
        self.reads
            .iter()
            .filter(|r| r.class == c && pred(&r.path))
            .count()
    }
}

/// The shared state of a [`WatchFs`] and the files it opened.
#[derive(Default)]
pub struct Watch {
    armed: AtomicBool,
    db: OnceLock<Weak<Db>>,
    peak: AtomicU64,
    reads: Mutex<Vec<Read>>,
}

impl fmt::Debug for Watch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Watch")
            .field("armed", &self.armed.load(Ordering::Relaxed))
            .field("peak", &self.peak.load(Ordering::Relaxed))
            .finish()
    }
}

fn background(db: &Db) -> u64 {
    db.memory_usage().background.live
}

impl Watch {
    fn sample(&self) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        if let Some(db) = self.db.get().and_then(Weak::upgrade) {
            self.peak.fetch_max(background(&db), Ordering::SeqCst);
        }
    }

    fn note(&self, path: &Path, offset: u64, len: u64) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        self.reads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Read {
                path: path.to_path_buf(),
                class: current_class(),
                offset,
                len,
            });
    }

    /// Runs `f` with the watch armed on `db` (the store opened over this
    /// watch's [`WatchFs`]).
    pub fn during<R>(&self, db: &Arc<Db>, f: impl FnOnce() -> R) -> (R, Observed) {
        let _ = self.db.set(Arc::downgrade(db));
        assert!(
            self.db
                .get()
                .and_then(Weak::upgrade)
                .is_some_and(|d| Arc::ptr_eq(&d, db)),
            "test bug: one Watch per store"
        );
        self.reads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let base = background(db);
        self.peak.store(base, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
        let r = f();
        self.armed.store(false, Ordering::SeqCst);
        let after = background(db);
        let reads = std::mem::take(&mut *self.reads.lock().unwrap_or_else(|e| e.into_inner()));
        let peak = self.peak.load(Ordering::SeqCst);
        (
            r,
            Observed {
                base,
                peak,
                after,
                reads,
            },
        )
    }

    /// [`Db::verify`] under [`Watch::during`]; panics on `Err`.
    #[track_caller]
    pub fn verify(&self, db: &Arc<Db>) -> (VerifyReport, Observed) {
        let (r, o) = self.during(db, || db.verify());
        (r.unwrap_or_else(|e| panic!("verify returned Err: {e}")), o)
    }
}

/// An `Fs` that forwards every call to `inner` and lets its [`Watch`] see
/// every read.
#[derive(Debug)]
pub struct WatchFs {
    pub inner: Arc<dyn Fs>,
    pub watch: Arc<Watch>,
}

impl WatchFs {
    pub fn wrap(inner: Arc<dyn Fs>) -> (Arc<dyn Fs>, Arc<Watch>) {
        let watch = Arc::new(Watch::default());
        let fs: Arc<dyn Fs> = Arc::new(WatchFs {
            inner,
            watch: Arc::clone(&watch),
        });
        (fs, watch)
    }
}

#[derive(Debug)]
struct WatchFile {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    watch: Arc<Watch>,
}

impl ReadableFile for WatchFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.watch.sample();
        let r = self.inner.read_exact_at(offset, buf);
        self.watch.note(&self.path, offset, buf.len() as u64);
        self.watch.sample();
        r
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.watch.sample();
        let r = self.inner.read_block(offset, len, spare);
        self.watch.note(&self.path, offset, len as u64);
        self.watch.sample();
        r
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for WatchFs {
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
        let inner = self.inner.open(path)?;
        Ok(Arc::new(WatchFile {
            inner,
            path: path.to_path_buf(),
            watch: Arc::clone(&self.watch),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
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
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

/// A table file (`.gtb`).
pub fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

/// A WAL segment (`wal/*.log`).
pub fn is_wal(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
        && p.parent()
            .and_then(Path::file_name)
            .is_some_and(|d| d == "wal")
}

pub const MIB: u64 = 1 << 20;
