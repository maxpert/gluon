//! Slice OPS-4: [`Db::checkpoint`](super::Db::checkpoint), a consistent copy
//! of an open store.
//!
//! # The state it copies
//!
//! After a flush, one critical section of the state lock takes the current
//! version, the manifest's last sequence number `S` and `next_file`. The
//! tables of that version hold every write up to `S` and none above:
//!
//! - A flush appends its edit (the table, and the last sequence number of
//!   the memtable it wrote) and installs the version with that table in one
//!   critical section of the same lock, and memtables are flushed in the
//!   order they were sealed. So the version and `S` always name the same
//!   memtables, the oldest ones without a gap. A compaction changes which
//!   tables hold the writes, not which writes they hold, and not `S`.
//! - The one exception is a store whose log was replayed into a memtable at
//!   open: `S` counts that memtable before a table holds it. The flush at
//!   the start of the call has put it in a table by then.
//! - The same flush covers every write acknowledged before the call.
//! - A batch is in one memtable, so it is copied whole or not at all.
//!
//! `Core::visible` may be ahead of `S`, by the writes in memtables, so it is
//! not used.
//!
//! # Order on disk
//!
//! Each step is durable before the next starts:
//!
//! 1. `dir` and `dir/wal` created; every table linked (its bytes are synced
//!    already, before the edit that added it) or copied and synced; `dir`
//!    synced. From here on every state holds the tables, and a directory
//!    with tables and no `CURRENT` does not open.
//! 2. `LOCK`, and one new log segment, only a header; the segment and `wal/`
//!    synced.
//! 3. The manifest, a snapshot whose log floor is that segment; it and `dir`
//!    synced. `CURRENT` written through `CURRENT.tmp`; `dir` synced
//!    ([`ManifestWriter::create`]).
//! 4. `dir`'s parent synced.
//!
//! No lock of the store is held during any of it. The version is pinned as a
//! long-lived reader pins it, so compactions defer the deletion of its
//! tables rather than wait.

use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{
    BgState, CheckpointReport, Core, LOCK_FILE, Version, WAL_DIR, alloc_number, copy_file,
    lock_store, missing_is_corruption, parent_dir,
};
use crate::error::{Error, Result};
use crate::fs::gate::{IoClass, with_class};
use crate::fs::{FileLock, Fs};
use crate::manifest::{ManifestWriter, VersionState, manifest_path, page_rounded};
use crate::table::table_path;
use crate::wal::{self, StoreKey, WalWriter};

/// Keeps the tables of a version on disk until it drops, and no memtable.
struct TablePin<'a> {
    core: &'a Core,
    version: Option<Arc<Version>>,
}

impl Drop for TablePin<'_> {
    fn drop(&mut self) {
        // The version first, so that its tables' handles are gone by the
        // time the worker is told to purge.
        drop(self.version.take());
        self.core.unpin_long();
    }
}

/// What a call has created so far, for [`Made::undo`].
#[derive(Default)]
struct Made {
    dirs: Vec<PathBuf>,
    tables: Vec<PathBuf>,
    /// `LOCK`, then the files that make a store of the directory, oldest
    /// first. Some may not exist.
    rest: Vec<PathBuf>,
    /// The copy's store lock, once taken. Kept here so that [`Made::undo`]
    /// still holds it: nobody else opens a copy that is being removed.
    lock: Option<Box<dyn FileLock>>,
}

impl Made {
    /// Removes it all, after an error that the caller returns: a failure
    /// here is not reported, and does not stop the rest.
    ///
    /// The tables go last, and only after the removal of the other files is
    /// synced: a power loss must not leave those without the tables, which
    /// would open as a new store.
    fn undo(&self, fs: &dyn Fs) {
        for f in self.rest.iter().rev() {
            let _ = fs.remove(f);
        }
        if !self.rest.is_empty() {
            for d in self.dirs.iter().rev() {
                let _ = fs.sync_dir(d);
            }
        }
        for t in &self.tables {
            let _ = fs.remove(t);
        }
        for d in self.dirs.iter().rev() {
            let _ = fs.remove_dir(d);
        }
        if let Some(d) = self.dirs.first() {
            let _ = fs.sync_dir(&parent_dir(d));
        }
    }
}

impl Core {
    /// See [`Db::checkpoint`](super::Db::checkpoint) and the module docs.
    pub(super) fn checkpoint(&self, dir: &Path) -> Result<CheckpointReport> {
        self.check_checkpoint_dir(dir)?;
        self.refuse_isolated(&self.state(), &self.current().version)?;
        self.flush()?;

        // Registered before the state lock is taken: it may wake waiters of
        // the table cache.
        self.pin_long();
        let mut pin = TablePin {
            core: self,
            version: None,
        };
        // The version and `last_seq` must be read in one hold of the state
        // lock: a flush changes both in one hold (see "The state it copies").
        // Read apart, with a flush between them, `last_seq` could count
        // writes that no table of the version holds, and the copy would lose
        // them silently, or tables could hold writes above `last_seq`, whose
        // numbers the copy would give out again.
        let (version, last_seq, next_file) = {
            let mut st = self.state();
            let version = pin.version.insert(Arc::clone(&self.current.load().version));
            self.refuse_isolated(&st, version)?;
            let last_seq = st.manifest_mut()?.last_seq();
            (version, last_seq, self.next_file.load(Ordering::Relaxed))
        };
        let state = VersionState {
            levels: version.metas(),
            log_number: 0, // Set with the segment's number.
            next_file,
            last_seq,
            identity: self.identity,
        };

        with_class(IoClass::Background, || {
            let mut made = Made::default();
            let r = self.write_checkpoint(dir, state, &mut made);
            if r.is_err() {
                made.undo(&*self.fs);
            }
            r
        })
    }

    fn check_checkpoint_dir(&self, dir: &Path) -> Result<()> {
        let refuse = |why: &str| {
            let dir = dir.display();
            Err(Error::InvalidArgument(format!("checkpoint {dir}: {why}")))
        };
        if is_inside(dir, &self.dir) {
            return refuse("inside the store's own directory");
        }
        if self.fs.exists(dir) {
            return refuse("it exists already");
        }
        if !self.fs.exists(&parent_dir(dir)) {
            return refuse("its parent directory does not exist");
        }
        Ok(())
    }

    /// `Corruption` if `version` holds a table isolated as damaged: the copy
    /// would not verify clean, and may be meant to replace a good one.
    fn refuse_isolated(&self, st: &BgState, version: &Version) -> Result<()> {
        for (level, t) in version
            .levels
            .iter()
            .enumerate()
            .flat_map(|(l, ts)| ts.iter().map(move |t| (l, t)))
        {
            if let Some(b) = st.bad.get(&t.meta.number) {
                return Err(Error::Corruption(format!(
                    "checkpoint refused: table {:016x}.gtb (L{level}) is isolated as corrupt \
                     ({}): run gluon-fsck --repair",
                    t.meta.number, b.error
                )));
            }
        }
        Ok(())
    }

    /// Steps 1 to 4 of the module docs. `state` is the source's; its log
    /// floor and `next_file` are replaced by the copy's. The numbers of the
    /// copy's segment and manifest continue from the source's counter, which
    /// is left alone.
    fn write_checkpoint(
        &self,
        dir: &Path,
        mut state: VersionState,
        made: &mut Made,
    ) -> Result<CheckpointReport> {
        let fs = &self.fs;
        let mut report = CheckpointReport {
            last_seq: state.last_seq,
            ..CheckpointReport::default()
        };

        // 1. The directories and the tables.
        fs.create_dir(dir).map_err(|e| match e.kind() {
            // Created or removed since the check.
            io::ErrorKind::AlreadyExists
            | io::ErrorKind::NotFound
            | io::ErrorKind::NotADirectory => {
                Error::InvalidArgument(format!("checkpoint {}: {e}", dir.display()))
            }
            // A symlink to nothing, which `Fs::exists` follows.
            _ if is_listed(&**fs, dir) => {
                Error::InvalidArgument(format!("checkpoint {}: {e}", dir.display()))
            }
            _ => e.into(),
        })?;
        made.dirs.push(dir.to_path_buf());
        let wal_dir = dir.join(WAL_DIR);
        fs.create_dir(&wal_dir)?;
        made.dirs.push(wal_dir);
        for t in state.levels.iter().flatten() {
            let (from, to) = (table_path(&self.dir, t.number), table_path(dir, t.number));
            let f = fs
                .open(&from)
                .map_err(|e| missing_is_corruption(e.into(), &from))?;
            let len = f.len();
            if page_rounded(len) != t.size {
                return Err(Error::corruption(format!(
                    "{}: {len} bytes, but the manifest records {}",
                    from.display(),
                    t.size
                )));
            }
            match fs.hard_link(&from, &to) {
                Ok(()) => {
                    made.tables.push(to);
                    report.files_linked += 1;
                }
                Err(e) if copy_instead(&e) => {
                    let mut out = fs.create(&to)?;
                    made.tables.push(to);
                    copy_file(&*f, &mut *out, len, &self.ledger)?;
                    report.files_copied += 1;
                }
                Err(e) => return Err(e.into()),
            }
            report.tables += 1;
            report.bytes += len;
        }
        fs.sync_dir(dir)?;

        // 2. `LOCK`, which a read-only open needs. Its creation fails if the
        //    file is there, and it is held until the copy is complete, or
        //    removed again after an error: from here on nobody else writes in
        //    `dir`, and every file named below is this call's to remove.
        let lock_path = dir.join(LOCK_FILE);
        let mut lock_file = fs.create(&lock_path)?;
        made.rest.push(lock_path);
        lock_file.sync()?;
        drop(lock_file);
        made.lock = lock_store(&**fs, dir, false)?;
        let log = alloc_number(&mut state.next_file)?;
        let manifest = alloc_number(&mut state.next_file)?;
        state.log_number = log;
        made.rest.push(wal::segment_path(dir, log));
        let key = StoreKey::of(&state.identity.store_uuid);
        WalWriter::create_keyed(fs, dir, log, key, 0, 0, state.last_seq + 1)?;

        // 3. The manifest, then `CURRENT`.
        made.rest.push(manifest_path(dir, manifest));
        made.rest.push(dir.join(super::CURRENT_TMP));
        made.rest.push(dir.join(super::CURRENT));
        ManifestWriter::create(fs, dir, manifest, &state)?;

        // 4. The entry of `dir` itself.
        fs.sync_dir(&parent_dir(dir))?;
        Ok(report)
    }
}

/// Whether a table that cannot be linked for this reason is copied: another
/// file system, one without hard links, or a file with too many of them.
/// Linux reports the second as `PermissionDenied`.
fn copy_instead(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::CrossesDevices
            | io::ErrorKind::Unsupported
            | io::ErrorKind::PermissionDenied
            | io::ErrorKind::TooManyLinks
    )
}

/// Whether `dir`'s parent has an entry of its name, whatever it is.
fn is_listed(fs: &dyn Fs, dir: &Path) -> bool {
    dir.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            fs.list(&parent_dir(dir))
                .is_ok_and(|names| names.iter().any(|n| n == name))
        })
}

/// Whether `dir` is `store` or below it, by their paths alone, with `.` and
/// `..` resolved in the text. A relative and an absolute path never match.
fn is_inside(dir: &Path, store: &Path) -> bool {
    let (dir, store) = (resolved(dir), resolved(store));
    // Below a relative store such as `.`, a path that still climbs is outside.
    dir.is_absolute() == store.is_absolute()
        && dir
            .strip_prefix(&store)
            .is_ok_and(|rest| rest.components().next() != Some(Component::ParentDir))
}

/// `path` without `.` and, where the text allows, without `..`.
fn resolved(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir) => {}
                _ => out.push(c),
            },
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_inside_the_store_by_its_text() {
        for (dir, store, want) in [
            ("/db", "/db", true),
            ("/db/", "/db", true),
            ("/db/a/b", "/db", true),
            ("/x/../db/a", "/db", true),
            ("/../db/a", "/db", true),
            ("./db/a", "db", true),
            ("a", ".", true),
            ("/db2", "/db", false),
            ("/db/../a", "/db", false),
            ("/", "/db", false),
            ("a", "db", false),
            ("../a", ".", false),
            ("../a", "..", true),
            ("../../a", "..", false),
            ("/a", ".", false),
            ("db/a", "/db", false),
        ] {
            assert_eq!(
                is_inside(Path::new(dir), Path::new(store)),
                want,
                "{dir} in {store}"
            );
        }
    }

    #[test]
    fn only_a_link_that_cannot_be_made_becomes_a_copy() {
        use io::ErrorKind::*;
        for k in [CrossesDevices, Unsupported, PermissionDenied, TooManyLinks] {
            assert!(copy_instead(&k.into()), "{k:?}");
        }
        for k in [NotFound, AlreadyExists, StorageFull, Other] {
            assert!(!copy_instead(&k.into()), "{k:?}");
        }
    }
}
