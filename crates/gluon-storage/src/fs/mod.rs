//! File-system abstraction.
//!
//! The engine touches storage only through [`Fs`]. Two implementations exist:
//!
//! - [`StdFs`]: real files. Point it at a RAM disk (`tmpfs`, a macOS RAM
//!   volume) to measure the CPU pipeline without device latency, or at an SSD
//!   to measure the whole system.
//! - [`SimFs`]: an in-memory file system that models what survives a power
//!   loss: unsynced writes may be lost, torn at sector granularity, or
//!   persisted out of order, and directory entries are durable only after the
//!   directory is synced. The crash harness uses it.
//!
//! The interface is synchronous and positional. An asynchronous,
//! completion-based interface for `io_uring` comes later and sits beside this
//! one; it does not change what is persisted.

use std::fmt::Debug;
use std::io;
use std::path::Path;
use std::sync::Arc;

mod sim;
mod std_fs;

pub use sim::{CrashKind, SimFs, SimRng};
pub use std_fs::StdFs;

/// A file being written sequentially.
///
/// A byte appended to it is in one of three states (slice 014):
///
/// 1. **In the process**: [`WritableFile::append`] may keep it in a
///    user-space buffer. A process crash loses it.
/// 2. **Handed to the OS**: [`WritableFile::flush`] (or `sync`) has passed
///    it to the kernel (`write(2)` completed). A process crash keeps it; a
///    power loss may lose it.
/// 3. **Durable**: [`WritableFile::sync`] has returned. Both crashes keep it.
///
/// Dropping a writer hands what it still holds to the OS, ignoring errors,
/// as `std::io::BufWriter` does. Nothing may rely on that for durability.
pub trait WritableFile: Send + Debug {
    /// Appends `data`. The bytes may stay in the process until
    /// [`WritableFile::flush`] or [`WritableFile::sync`]; they are not
    /// durable until `sync` returns.
    fn append(&mut self, data: &[u8]) -> io::Result<()>;
    /// Hands every byte appended so far to the OS, as one OS write of
    /// whatever is still in the process, and returns once it is handed over.
    /// A process crash then keeps those bytes; a power loss may still lose
    /// them. With nothing in the process it does nothing.
    ///
    /// Required, with no default (slice 014 review, L4), so that a wrapper
    /// around another `WritableFile` that forgets to forward it fails to
    /// compile instead of keeping the inner file's bytes in the process. A
    /// file whose `append` already reaches the OS implements it as a no-op.
    fn flush(&mut self) -> io::Result<()>;
    /// Hands every appended byte to the OS and makes it durable
    /// (`fdatasync`, or `F_FULLFSYNC` on macOS).
    fn sync(&mut self) -> io::Result<()>;
    /// Bytes appended so far, including any still in the process.
    fn len(&self) -> u64;
    /// Whether nothing has been appended.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A file opened for positional reads. Shared between readers.
pub trait ReadableFile: Send + Sync + Debug {
    /// Fills `buf` from `offset`; a short file is an `UnexpectedEof` error.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// File length in bytes.
    fn len(&self) -> u64;
    /// Whether the file is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The file-system operations the engine needs.
pub trait Fs: Send + Sync + Debug {
    /// Creates a directory and its parents.
    fn create_dir_all(&self, path: &Path) -> io::Result<()>;
    /// Creates a new file for appending. Fails if the file exists: the engine
    /// never reuses a file name.
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>>;
    /// Opens an existing file for reading.
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>>;
    /// Atomically replaces `to` with `from`. Durable after `sync_dir`.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;
    /// Removes a file. Durable after `sync_dir`.
    fn remove(&self, path: &Path) -> io::Result<()>;
    /// Names of the entries in a directory, sorted.
    fn list(&self, dir: &Path) -> io::Result<Vec<String>>;
    /// Makes the directory's entries (creates, renames, removes) durable.
    fn sync_dir(&self, dir: &Path) -> io::Result<()>;
    /// Whether a path exists.
    fn exists(&self, path: &Path) -> bool;
    /// Makes every byte written to the file at `path` durable, whoever wrote
    /// it: after a process crash, the page cache may hold bytes that a reader
    /// sees but that are not yet on stable media.
    ///
    /// The default fails with [`io::ErrorKind::Unsupported`], so an `Fs` that
    /// does not implement it fails closed (the caller poisons) instead of
    /// silently skipping the sync. [`StdFs`] and [`SimFs`] implement it.
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("sync_file is not implemented: {}", path.display()),
        ))
    }
    /// A fresh 64-bit value that binds a new file's records to that file
    /// (the manifest's header nonce). It need not be secret, only
    /// unpredictable to whoever chooses the bytes written into the file:
    /// [`StdFs`] draws it from OS-seeded randomness, and [`SimFs`] derives it
    /// deterministically from a per-instance counter, so crash seeds replay.
    fn nonce(&self) -> u64;

    /// Reads a whole file.
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        let f = self.open(path)?;
        let len = usize::try_from(f.len()).map_err(io::Error::other)?;
        let mut buf = vec![0u8; len];
        f.read_exact_at(0, &mut buf)?;
        Ok(buf)
    }
}
