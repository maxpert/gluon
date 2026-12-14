//! Slice 046 (§4): `GatedFs`, a two-class semaphore in front of table reads
//! and writes, driven by the controller (`fs::control`).
//!
//! RED-COMMIT STUB: the interface the tests pin; every body is `todo!()`.

use std::io;
use std::path::Path;
use std::sync::Arc;

pub use super::control::{
    ClassStats, ControlConfig, IoClass, IoKind, IoMode, IoRound, IoStats, Occupancy, Sample,
};
use super::{FileLock, Fs, IoClock, ReadableFile, WritableFile};

/// Runs `f` with this thread's I/O class set to `class`, and restores the
/// previous class after it, on unwind too.
pub fn with_class<R>(class: IoClass, f: impl FnOnce() -> R) -> R {
    let _ = (class, f);
    todo!("slice 046: with_class")
}

/// This thread's I/O class.
pub fn current_class() -> IoClass {
    todo!("slice 046: current_class")
}

/// An `Fs` that gates every table read and table write hand-over of
/// `inner` (§4) and forwards every method.
#[derive(Debug)]
pub struct GatedFs {
    inner: Arc<dyn Fs>,
}

impl GatedFs {
    /// Wraps `inner`. Adaptive if `cfg.adaptive` and `inner.io_clock()` is
    /// `Some`; static otherwise.
    pub fn new(inner: Arc<dyn Fs>, cfg: ControlConfig) -> GatedFs {
        let _ = (inner, cfg);
        todo!("slice 046: GatedFs::new")
    }

    /// The stats (§6): the controller's and the per-class counters.
    pub fn stats(&self) -> IoStats {
        todo!("slice 046: GatedFs::stats")
    }

    /// The last 64 rounds, oldest first.
    pub fn trace(&self) -> Vec<IoRound> {
        todo!("slice 046: GatedFs::trace")
    }

    /// Wakes every waiter and admits everything from now on (§4,
    /// "Shutdown").
    pub fn close(&self) {
        todo!("slice 046: GatedFs::close")
    }

    /// Overrides `T` and `B` (`testing::force_limits`, §8.4); `None`
    /// clears the override.
    pub fn force_limits(&self, limits: Option<(u32, u32)>) {
        let _ = limits;
        todo!("slice 046: GatedFs::force_limits")
    }

    /// Raises (`true`) or lowers the stall flag: while raised, background
    /// ops rank as foreground (§3, "Stall promotion").
    pub fn set_stalled(&self, stalled: bool) {
        let _ = stalled;
        todo!("slice 046: GatedFs::set_stalled")
    }
}

impl Fs for GatedFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let _ = (&self.inner, path);
        todo!("slice 046: GatedFs::create_dir_all")
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let _ = path;
        todo!("slice 046: GatedFs::create")
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let _ = path;
        todo!("slice 046: GatedFs::open")
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let _ = (from, to);
        todo!("slice 046: GatedFs::rename")
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        let _ = path;
        todo!("slice 046: GatedFs::remove")
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        let _ = dir;
        todo!("slice 046: GatedFs::list")
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        let _ = dir;
        todo!("slice 046: GatedFs::sync_dir")
    }
    fn exists(&self, path: &Path) -> bool {
        let _ = path;
        todo!("slice 046: GatedFs::exists")
    }
    fn nonce(&self) -> u64 {
        todo!("slice 046: GatedFs::nonce")
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        let _ = path;
        todo!("slice 046: GatedFs::lock")
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        todo!("slice 046: GatedFs::io_clock")
    }
}
