//! An `Fs` that forwards every call to [`StdFs`] and calls a hook before and
//! after each one that changes something. `kill` uses it to report where the
//! store is and to stop a thread at a chosen step; the planted faults use it
//! to make a write fail. `run` itself uses the plain [`StdFs`].

use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, StdFs, WritableFile};

/// One step: `op` on a file of the class `on`, before or after it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub op: &'static str,
    pub on: &'static str,
    pub after: bool,
}

/// What to do at a step. An error from the call before an operation is
/// returned instead of doing it.
pub trait Hook: Send + Sync {
    fn at(&self, step: Step) -> io::Result<()>;
}

/// What kind of file `path` is, by its name.
fn class(path: &Path) -> &'static str {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".gtb") {
        "table"
    } else if name.ends_with(".log") {
        "log"
    } else if name.starts_with("MANIFEST-") {
        "manifest"
    } else if name.starts_with("CURRENT") {
        "current"
    } else if name.starts_with("RESERVE") {
        "reserve"
    } else {
        "other"
    }
}

#[derive(Clone)]
pub struct HookFs {
    inner: Arc<dyn Fs>,
    hook: Arc<dyn Hook>,
}

impl fmt::Debug for HookFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookFs").finish_non_exhaustive()
    }
}

fn around<T>(
    hook: &dyn Hook,
    op: &'static str,
    on: &'static str,
    f: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    hook.at(Step {
        op,
        on,
        after: false,
    })?;
    let r = f()?;
    hook.at(Step {
        op,
        on,
        after: true,
    })?;
    Ok(r)
}

impl HookFs {
    pub fn new(hook: Arc<dyn Hook>) -> HookFs {
        HookFs {
            inner: Arc::new(StdFs),
            hook,
        }
    }
    fn on<T>(
        &self,
        op: &'static str,
        path: &Path,
        f: impl FnOnce() -> io::Result<T>,
    ) -> io::Result<T> {
        around(&*self.hook, op, class(path), f)
    }
}

struct Writer {
    inner: Box<dyn WritableFile>,
    hook: Arc<dyn Hook>,
    on: &'static str,
}

impl fmt::Debug for Writer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl WritableFile for Writer {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        around(&*self.hook, "append", self.on, || self.inner.append(data))
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        around(&*self.hook, "sync", self.on, || self.inner.sync())
    }
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        around(&*self.hook, "preallocate", self.on, || {
            self.inner.preallocate(len)
        })
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for HookFs {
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
        let inner = self.on("create", path, || self.inner.create(path))?;
        Ok(Box::new(Writer {
            inner,
            hook: Arc::clone(&self.hook),
            on: class(path),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.on("rename", to, || self.inner.rename(from, to))
    }
    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.on("link", to, || self.inner.hard_link(from, to))
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.on("remove", path, || self.inner.remove(path))
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        around(&*self.hook, "sync", "dir", || self.inner.sync_dir(dir))
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.on("sync", path, || self.inner.sync_file(path))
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
    fn simulated(&self) -> bool {
        self.inner.simulated()
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.inner.read_all(path)
    }
}
