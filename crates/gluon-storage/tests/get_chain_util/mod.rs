//! Shared helpers for `tests/get_chain_*.rs`: the chain of dependent cache
//! misses on a cached get.
//!
//! - [`CountFs`]: an `Fs` wrapper that counts block reads, so a test can
//!   tell a cache hit (no read) from a miss, and can refuse reads.
//! - [`run_child`]: re-runs one test of the current test binary in a child
//!   process with a given environment. `GLUON_PREFETCH` and `GLUON_SIMD` are
//!   read once per process, so their modes are compared across processes.
//! - [`seeds`] and [`TempDir`] (`$TMPDIR/gluon-get-chain-<name>-<random>`).

#![allow(dead_code)]

use std::hash::{BuildHasher, RandomState};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};

// ---------------------------------------------------------------------------
// Counting Fs

/// Switches and counters shared by every file a [`CountFs`] opens.
#[derive(Debug, Default)]
pub struct Ctl {
    fail: AtomicBool,
    /// `read_block` and `read_exact_at` calls, refused ones included.
    reads: AtomicU64,
}

impl Ctl {
    pub fn reads(&self) -> u64 {
        self.reads.load(Ordering::SeqCst)
    }
    /// Refuse every read with an I/O error.
    pub fn set_fail(&self, on: bool) {
        self.fail.store(on, Ordering::SeqCst);
    }
}

/// See the module notes.
#[derive(Debug, Clone)]
pub struct CountFs {
    pub inner: Arc<dyn Fs>,
    pub ctl: Arc<Ctl>,
}

impl CountFs {
    pub fn new(inner: Arc<dyn Fs>) -> CountFs {
        CountFs {
            inner,
            ctl: Arc::new(Ctl::default()),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    ctl: Arc<Ctl>,
}

impl CountReader {
    fn count(&self) -> io::Result<()> {
        self.ctl.reads.fetch_add(1, Ordering::SeqCst);
        if self.ctl.fail.load(Ordering::SeqCst) {
            return Err(io::Error::other("get_chain: read refused"));
        }
        Ok(())
    }
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.count()?;
        self.inner.read_exact_at(offset, buf)
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.count()?;
        self.inner.read_block(offset, len, spare)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        Ok(Arc::new(CountReader {
            inner,
            ctl: Arc::clone(&self.ctl),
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
}

// ---------------------------------------------------------------------------
// Files

/// The paths of the table files in `dir`, in name order (file number
/// order: names are `{n:016x}.gtb`).
pub fn tables(fs: &dyn Fs, dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs
        .list(dir)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| dir.join(n))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// Child processes

/// Runs the test `name` of this test binary in a child process with `env`
/// (a `None` value removes the variable), ignored or not, and returns its
/// output. Fails, with the child's output, unless exactly that one test
/// ran and passed.
pub fn run_child(name: &str, env: &[(&str, Option<&str>)]) -> String {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([
        name,
        "--exact",
        "--include-ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (k, v) in env {
        match v {
            Some(v) => cmd.env(k, v),
            None => cmd.env_remove(k),
        };
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` with {env:?} failed ({}):\n{text}",
        out.status
    );
    text
}

// ---------------------------------------------------------------------------
// Seeds and scratch directories

/// `GLUON_<var>_SEED` replays one seed; else `GLUON_<var>_SEEDS` seeds
/// (default `default`) from 0.
pub fn seeds(var: &str, default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var(format!("GLUON_{var}_SEED"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var(format!("GLUON_{var}_SEEDS"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// A fresh directory `$TMPDIR/gluon-get-chain-<name>-<random>`, removed again on
/// drop unless the thread is panicking. The random part only keeps
/// concurrent runs apart; no result depends on it.
#[derive(Debug)]
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = std::env::temp_dir().join(format!("gluon-get-chain-{name}-{r:016x}"));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
