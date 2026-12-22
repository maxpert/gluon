//! The file system an open writes through (slice 032, a full disk).
//!
//! [`OpenFs`] wraps the store's [`Fs`] for the length of one open, in one
//! of two modes:
//!
//! - **Tracking** (a read-write open). While the open runs:
//!   - every file it creates is recorded, so that a failed open can remove
//!     the partial files it created itself, and only those (ruling 4); a
//!     created file renamed elsewhere leaves the record (the seal's
//!     `.seal`, renamed over the tail, is the tail now), except a table's
//!     `build-` file, which stays the attempt's under its final name (slice
//!     RPR-1), and a rename onto
//!     `CURRENT` commits the open: the new manifest is current, every file
//!     created before it is referenced, and nothing is removed after it.
//!     A rename that returns an error commits only if `CURRENT` then names
//!     the new manifest (review round 2, L3): a rename can complete and
//!     still fail (review round 1, finding 2: a non-idempotent rename
//!     retried over NFS returns ENOENT), or fail before taking effect.
//!     After a failed one `CURRENT` is read back: it commits if its first
//!     line names the newest manifest the attempt created, or if the read
//!     fails (the conservative choice: nothing is removed). Slice 031: the
//!     read-back reads at most that name and a newline, into a buffer
//!     charged to the background share of the attempt's ledger;
//!   - every [`WritableFile::sync`] first calls [`WritableFile::flush`]
//!     (ruling 2), so that a `StorageFull` from the sync itself comes from
//!     the fsync (delayed allocation, NFS), not from handing bytes to the
//!     OS. A `StorageFull` from a `create`, an `append`, a hand-over, a
//!     `rename`, a `create_dir` or a `create_dir_all` (review round 1,
//!     finding 4) means out of space; one from the fsync, [`Fs::sync_file`]
//!     or [`Fs::sync_dir`] does not, and the open is not rerun after it, as
//!     no in-process retry of a failed fsync is safe (slice 030,
//!     fsyncgate). [`OpenFs::out_of_space`] tells the two apart. A
//!     `StorageFull` from any other call (a read, a file open, a list) is
//!     not out of space either: the open fails with it. (A `create_dir` of
//!     step 1, before the store lock, is not retried: `Db::open` returns
//!     its error before any attempt.)
//!
//!   Once the open ends ([`OpenFs::finish`]) it passes every call straight
//!   through and records nothing: the WAL and manifest writers the open
//!   created keep their (wrapped) files for the life of the store.
//! - **Deny** (a read-only open, rule 7). Every mutating call fails with
//!   `PermissionDenied`, before it reaches the file system: the open writes
//!   nothing by construction, and a code path that tried to would fail
//!   rather than write. Reads and [`Fs::lock_existing`] pass through.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::budget::{self, Ledger};
use crate::fs::{FileLock, Fs, ReadableFile, WritableFile};

/// What an [`OpenFs`] recorded during one attempt of an open.
#[derive(Debug, Default)]
struct Track {
    /// Files created and not since renamed away, in creation order.
    created: Vec<PathBuf>,
    /// A rename onto `CURRENT` installed the attempt's manifest, or may have
    /// (review round 1, finding 2; review round 2, L3).
    committed: bool,
    /// An fsync (`sync` after a successful `flush`, `sync_file`,
    /// `sync_dir`) failed with `StorageFull`.
    fsync_full: bool,
    /// A `create`, an `append`, a hand-over to the OS (`flush`, or the
    /// flush before a sync), a `rename` or a directory creation failed with
    /// `StorageFull`: out of space (ruling 2; review round 1, finding 4).
    out_of_space: bool,
}

#[derive(Debug)]
struct Shared {
    /// `<dir>/CURRENT`.
    current: PathBuf,
    /// Tracking: the open is running. Cleared by [`OpenFs::finish`].
    active: AtomicBool,
    deny: bool,
    track: Mutex<Track>,
    /// The running attempt's ledger (slice 031): the `CURRENT` read-back
    /// is charged to its background share. Set by [`OpenFs::restart`],
    /// cleared by [`OpenFs::finish`].
    ledger: Mutex<Option<Arc<Ledger>>>,
}

impl Shared {
    fn track(&self) -> MutexGuard<'_, Track> {
        self.track.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn ledger(&self) -> MutexGuard<'_, Option<Arc<Ledger>>> {
        self.ledger.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Records an fsync's `StorageFull`, while the open runs.
    fn note_sync<T>(&self, r: io::Result<T>) -> io::Result<T> {
        if let Err(e) = &r
            && e.kind() == io::ErrorKind::StorageFull
            && self.active()
        {
            self.track().fsync_full = true;
        }
        r
    }

    /// Records a `StorageFull` from a create, a write or a hand-over, while
    /// the open runs.
    fn note_write<T>(&self, r: io::Result<T>) -> io::Result<T> {
        if let Err(e) = &r
            && e.kind() == io::ErrorKind::StorageFull
            && self.active()
        {
            self.track().out_of_space = true;
        }
        r
    }

    fn denied(&self, what: &str, path: &Path) -> io::Result<()> {
        if self.deny {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{what} {}: the store was opened read-only, and writes nothing",
                    path.display()
                ),
            ));
        }
        Ok(())
    }
}

/// See the module docs.
#[derive(Clone)]
pub(super) struct OpenFs {
    inner: Arc<dyn Fs>,
    shared: Arc<Shared>,
}

impl fmt::Debug for OpenFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenFs")
            .field("inner", &self.inner)
            .field("deny", &self.shared.deny)
            .finish_non_exhaustive()
    }
}

impl OpenFs {
    fn new(inner: Arc<dyn Fs>, dir: &Path, deny: bool) -> OpenFs {
        OpenFs {
            inner,
            shared: Arc::new(Shared {
                current: dir.join(super::CURRENT),
                active: AtomicBool::new(!deny),
                deny,
                track: Mutex::default(),
                ledger: Mutex::default(),
            }),
        }
    }

    /// Tracking mode, for a read-write open of the store in `dir`.
    pub(super) fn tracking(inner: Arc<dyn Fs>, dir: &Path) -> OpenFs {
        OpenFs::new(inner, dir, false)
    }

    /// Deny mode, for a read-only open.
    pub(super) fn deny(inner: Arc<dyn Fs>, dir: &Path) -> OpenFs {
        OpenFs::new(inner, dir, true)
    }

    /// Forgets what the last attempt recorded, before the next one, which
    /// charges `ledger`.
    pub(super) fn restart(&self, ledger: &Arc<Ledger>) {
        *self.shared.track() = Track::default();
        *self.shared.ledger() = Some(Arc::clone(ledger));
    }

    /// The files the attempt created that a failed open removes: none once
    /// it committed, else every file it created and did not rename away.
    pub(super) fn take_partial(&self) -> Vec<PathBuf> {
        let mut t = self.shared.track();
        if t.committed {
            return Vec::new();
        }
        std::mem::take(&mut t.created)
    }

    /// Whether the attempt ran out of space (ruling 2): a `create`, an
    /// `append`, a hand-over to the OS, a `rename` or a directory creation
    /// failed with `StorageFull`, and no fsync did. Only then may the open release the reserve and rerun.
    pub(super) fn out_of_space(&self) -> bool {
        let t = self.shared.track();
        t.out_of_space && !t.fsync_full
    }

    /// After a rename onto `CURRENT` that returned an error (review round
    /// 2, L3): whether `CURRENT`'s first line names the newest manifest the
    /// attempt created (`MANIFEST-<16 hex>`, its file name). If `CURRENT`
    /// cannot be read, or the attempt created no manifest, the attempt counts
    /// as committed, the conservative choice: nothing is removed. The open
    /// fails with the rename's error either way.
    ///
    /// Slice 031 (the 032 lows): it reads at most the name and a newline,
    /// which decides the first line as well as the whole file would (one
    /// open and one read, as a whole-file read), into a buffer charged to
    /// the background share of the attempt's ledger while it lives.
    fn current_names_new_manifest(&self) -> bool {
        let newest = self.shared.track().created.iter().rev().find_map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .filter(|n| n.starts_with("MANIFEST-"))
                .map(str::to_owned)
        });
        let Some(name) = newest else {
            return true;
        };
        let Ok(f) = self.inner.open(&self.shared.current) else {
            return true;
        };
        let want = name.len() as u64 + 1;
        let Ok(n) = usize::try_from(f.len().min(want)) else {
            return true;
        };
        let ledger = self.shared.ledger().clone();
        let _charge = ledger
            .as_ref()
            .map(|l| budget::Charge::new(l, budget::Kind::Background, n as u64));
        let mut b = vec![0u8; n];
        match f.read_exact_at(0, &mut b) {
            Ok(()) => b.split(|&c| c == b'\n').next() == Some(name.as_bytes()),
            Err(_) => true,
        }
    }

    /// The open is over: from now on every call passes straight through.
    pub(super) fn finish(&self) {
        self.shared.active.store(false, Ordering::Release);
        *self.shared.track() = Track::default();
        *self.shared.ledger() = None;
    }
}

/// A file created through an [`OpenFs`].
struct OpenWritable {
    inner: Box<dyn WritableFile>,
    shared: Arc<Shared>,
}

impl fmt::Debug for OpenWritable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl WritableFile for OpenWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let r = self.inner.append(data);
        self.shared.note_write(r)
    }

    fn flush(&mut self) -> io::Result<()> {
        let r = self.inner.flush();
        self.shared.note_write(r)
    }

    fn sync(&mut self) -> io::Result<()> {
        if !self.shared.active() {
            return self.inner.sync();
        }
        // Ruling 2: hand the bytes over first, so that a `StorageFull`
        // from the sync is the fsync's.
        let r = self.inner.flush();
        self.shared.note_write(r)?;
        let r = self.inner.sync();
        self.shared.note_sync(r)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for OpenFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.shared.denied("create_dir_all", path)?;
        let r = self.inner.create_dir_all(path);
        self.shared.note_write(r)
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.shared.denied("create_dir", path)?;
        let r = self.inner.create_dir(path);
        self.shared.note_write(r)
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.shared.denied("remove_dir", path)?;
        self.inner.remove_dir(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.shared.denied("create", path)?;
        let r = self.inner.create(path);
        let f = self.shared.note_write(r)?;
        if self.shared.active() {
            self.shared.track().created.push(path.to_path_buf());
        }
        Ok(Box::new(OpenWritable {
            inner: f,
            shared: Arc::clone(&self.shared),
        }))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.shared.denied("rename", from)?;
        let commit = self.shared.active() && to == self.shared.current;
        // Slice RPR-1: recorded before the rename, which can complete and
        // still fail. The number is new, so `to` is no older file.
        let build = self.shared.active()
            && from
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| super::parse_build_name(n).is_some());
        if build {
            self.shared.track().created.push(to.to_path_buf());
        }
        let r = self.inner.rename(from, to);
        // Review round 2, L3: a rename that returned an error committed
        // only if `CURRENT` now names the attempt's manifest (finding 2 of
        // round 1: a rename can complete and still fail, as one retried over
        // NFS returns ENOENT). One that failed before taking effect did not,
        // and the attempt's files are removed. Nothing is read when the
        // rename succeeds.
        if commit && (r.is_ok() || self.current_names_new_manifest()) {
            self.shared.track().committed = true;
        }
        self.shared.note_write(r)?;
        if self.shared.active() {
            self.shared
                .track()
                .created
                .retain(|p| p != from && (build || p != to));
        }
        Ok(())
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.shared.denied("remove", path)?;
        self.inner.remove(path)?;
        if self.shared.active() {
            self.shared.track().created.retain(|p| p != path);
        }
        Ok(())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.shared.denied("sync_dir", dir)?;
        let r = self.inner.sync_dir(dir);
        self.shared.note_sync(r)
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.shared.denied("sync_file", path)?;
        let r = self.inner.sync_file(path);
        self.shared.note_sync(r)
    }

    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }

    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.shared.denied("lock (creating the lock file)", path)?;
        self.inner.lock(path)
    }

    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }

    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.inner.read_all(path)
    }
}
