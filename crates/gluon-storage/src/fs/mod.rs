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
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_sys::AlignedBuf;

mod clock;
#[doc(hidden)]
pub mod control;
mod device;
pub mod gate;
mod sim;
mod std_fs;

pub use clock::IoClock;
#[doc(hidden)]
pub use device::SimDevice;
pub use sim::{CrashKind, Rot, SimFs, SimOp, SimRng};
pub use std_fs::StdFs;

/// Slice 046 (§4): whether `path` names a table file (`.gtb`), whose reads
/// and write hand-overs the I/O gate ([`gate::GatedFs`]) gates.
pub(crate) fn is_table_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gtb")
}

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

/// Bytes read from a file by [`ReadableFile::read_block`]: a range of a
/// buffer the read owns, which may be larger than the range and aligned
/// (slice 015). Derefs to the range.
#[derive(Debug)]
pub struct BlockBuf {
    buf: AlignedBuf,
    start: usize,
    len: usize,
}

impl BlockBuf {
    /// The `len` bytes at `start` of `buf`. A range outside `buf` is an
    /// `InvalidInput` error.
    pub fn new(buf: AlignedBuf, start: usize, len: usize) -> io::Result<BlockBuf> {
        if start.checked_add(len).is_none_or(|e| e > buf.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("range {start}+{len} outside a {} B buffer", buf.len()),
            ));
        }
        Ok(BlockBuf { buf, start, len })
    }

    /// Shortens the range to its first `len` bytes; a longer `len` does
    /// nothing.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// The size of the whole buffer the bytes live in: the memory this
    /// value holds, which is what the block cache charges for it.
    pub fn alloc_len(&self) -> usize {
        self.buf.len()
    }

    /// The whole buffer, for reuse by a later read.
    pub fn into_inner(self) -> AlignedBuf {
        self.buf
    }
}

impl Deref for BlockBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // In range: `new` checked it and `truncate` only shrinks it.
        &self.buf[self.start..self.start + self.len]
    }
}

/// IL4 review round 1: a compaction input's ILV iterator moves a carried
/// page next to its user's own pages in the buffer it read (`table2.rs`,
/// `Table2Iter::load_ilv_span`).
impl DerefMut for BlockBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // In range, as `deref`.
        &mut self.buf[self.start..self.start + self.len]
    }
}

/// A file opened for positional reads. Shared between readers.
pub trait ReadableFile: Send + Sync + Debug {
    /// Fills `buf` from `offset`; a short file is an `UnexpectedEof` error.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Reads exactly `len` bytes at `offset` (a short file is an
    /// `UnexpectedEof` error) into a buffer this call owns and returns
    /// them, possibly as a range of a larger, aligned buffer (slice 015:
    /// the uncached [`StdFs`] returns the aligned buffer it read into, so
    /// the block is not copied out of it). `spare` is a buffer from an
    /// earlier call that the read may reuse.
    ///
    /// The default reads with [`ReadableFile::read_exact_at`] into `spare`
    /// if it is large enough, else into a fresh buffer of exactly `len`
    /// bytes. A wrapper `ReadableFile` should forward this call, or its
    /// inner file's aligned reads are copied.
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let mut buf = match spare.map(BlockBuf::into_inner) {
            Some(b) if b.len() >= len => b,
            _ => AlignedBuf::zeroed(len, 1)?,
        };
        self.read_exact_at(offset, &mut buf[..len])?;
        BlockBuf::new(buf, 0, len)
    }
    /// File length in bytes.
    fn len(&self) -> u64;
    /// The file's path, if the handle knows it (slice FMT-A): only names
    /// the file in an error.
    fn path(&self) -> Option<PathBuf> {
        None
    }
    /// Whether the file is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A held lock from [`Fs::lock`] (slice 026). Dropping it releases the
/// lock. It carries no operations: holding it is the point.
pub trait FileLock: Send + Sync + Debug {}

/// The file-system operations the engine needs.
pub trait Fs: Send + Sync + Debug {
    /// Creates a directory and its parents.
    fn create_dir_all(&self, path: &Path) -> io::Result<()>;
    /// Creates one directory, whose parent exists: `Ok` if this call created
    /// it, `Err` of kind `AlreadyExists` if a directory is already there
    /// (slice 030 review round 3: open tells which entries it made, without
    /// reading the store before its lock).
    ///
    /// The default calls [`Fs::create_dir_all`] and so reports every
    /// directory as created: a caller that is strict about the entries it
    /// created stays strict.
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.create_dir_all(path)
    }
    /// Removes an empty directory; durable after `sync_dir` of its parent
    /// (slice 030 review round 4: a failed open of a new store removes the
    /// directories [`Fs::create_dir`] reported it created).
    ///
    /// The default fails with `Unsupported`, as the default `create_dir`
    /// reports directories that already existed as created: override both
    /// or neither.
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("{}: remove_dir is not supported", path.display()),
        ))
    }
    /// Creates a new file for appending. Fails if the file exists: the engine
    /// never reuses a file name.
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>>;
    /// Opens an existing file for reading.
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>>;
    /// Atomically replaces `to` with `from`. Durable after `sync_dir`.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;
    /// Slice OPS-4: gives the file at `from` the second name `to`, which must
    /// not exist (`AlreadyExists`). Both names are then the same file, until
    /// each is removed. Durable after `sync_dir` of `to`'s directory; the
    /// file's bytes are as durable as they were.
    ///
    /// The default fails with `Unsupported`, and a link to another file
    /// system fails with `CrossesDevices`: the caller then copies the file.
    /// A wrapper `Fs` forwards it, or every checkpoint through it copies.
    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "{} -> {}: hard_link is not supported",
                from.display(),
                to.display()
            ),
        ))
    }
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
    /// Takes an exclusive lock on the file at `path` without blocking
    /// (slice 026, DUR-1), creating the file if it is missing; the file is
    /// never deleted. The lock is held until the returned guard drops. A lock
    /// already held, by this process or another, is an error, and nothing
    /// else changes.
    ///
    /// Required, with no default, so that a wrapper `Fs` that forgets to
    /// forward it fails to compile instead of opening a store unlocked.
    /// [`StdFs`] locks the file itself (`File::try_lock`); [`SimFs`] keeps a
    /// registry of held paths, which [`SimFs::crash`] empties (a dead
    /// process holds no lock). `Db::open` locks `<dir>/LOCK`.
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>>;

    /// Slice 032 (ruling 5): [`Fs::lock`] for a read-only open, which
    /// writes nothing: the file at `path` must exist already, and a missing
    /// one is an error of kind `NotFound`; nothing is created.
    ///
    /// The default fails with `io::ErrorKind::Unsupported` and never calls
    /// [`Fs::lock`], which may create the file (review round 1, finding 6,
    /// ruling 5): a wrapper `Fs` must forward it explicitly. [`StdFs`] opens
    /// the file without creating it; [`SimFs`] keeps a registry and makes
    /// no file, so its version is its `lock`.
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "{}: this file system does not implement Fs::lock_existing, which a \
                 read-only open needs",
                path.display()
            ),
        ))
    }

    /// Slice 046 (§5): the clock the I/O gate times ops with, if this file
    /// system has one. `StdFs` returns a monotonic `Instant`-based clock,
    /// `SimFs` a virtual one once a device is set
    /// (`SimFs::set_device`). The default, `None`, runs the gate in static
    /// mode; a wrapper `Fs` forwards its inner file system's.
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        None
    }

    /// Slice CE (C9c, design 06 §4.5): whether this is the power-loss
    /// simulator (`SimFs`). The engine then starts no encode workers and
    /// encodes on each job's own thread. The default is `false`; a wrapper
    /// `Fs` forwards its inner file system's.
    fn simulated(&self) -> bool {
        false
    }

    /// Reads a whole file.
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        let f = self.open(path)?;
        let len = usize::try_from(f.len()).map_err(io::Error::other)?;
        let mut buf = vec![0u8; len];
        f.read_exact_at(0, &mut buf)?;
        Ok(buf)
    }
}
