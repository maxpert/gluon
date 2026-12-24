//! [`Fs`] over the operating system's files.
//!
//! [`StdFs::uncached`] is the same file system with the OS page cache bypassed
//! for table files (`*.gtb`), so every cached table byte is inside the
//! process, in the block cache.
//!
//! Reads of table files are aligned. A read of `[off, off + len)` is one OS
//! read (`gluon_sys::pread`) of `[floor(off, A), ceil(off + len, A))` into a
//! buffer aligned to `M`, and the requested range is exposed from that buffer:
//! [`ReadableFile::read_block`] returns the aligned buffer itself, with no
//! copy; [`ReadableFile::read_exact_at`] copies the range into the caller's
//! buffer, unless the read is already aligned (offset and length multiples of
//! `A`, the caller's buffer at a multiple of `M`), which it reads straight
//! into the caller's buffer: the same OS read, with no buffer of its own and
//! no copy (the point read's scratch). `A` and `M` are the override given to
//! [`StdFs::uncached_with_alignment`], else `gluon_sys::io_alignment` of the
//! table file, detected once per file when it is opened (tables are opened
//! once and kept open).
//!
//! - macOS: `F_NOCACHE` on the descriptor of every table file opened or
//!   created, for reads and writes alike. `F_NOCACHE` does not require
//!   alignment, but an unaligned read goes through the VM in whole pages
//!   (about 20 KiB of device traffic per ~4 KiB block); an aligned one
//!   moves only the aligned range.
//! - Linux: table files are opened for reading with `O_DIRECT`, which the
//!   aligned reads satisfy as long as the alignment is at least what the
//!   device needs (the detected one is; an override below it makes reads
//!   fail with `EINVAL`). Where the `O_DIRECT` open fails (a file system
//!   without direct I/O, such as `tmpfs` before Linux 6.6), the file is
//!   opened normally and each aligned read is followed by
//!   `posix_fadvise(DONTNEED)` on the aligned range, which, being whole
//!   pages, drops them. Writes to table files are unchanged: buffered,
//!   with `posix_fadvise(DONTNEED)` on the whole file after each sync.
//! - Other unix platforms: aligned reads (to the override, or 4 KiB),
//!   without any page cache bypass.
//!
//! A table file's length is taken once at open: tables are immutable once
//! written, so a read reaching past that length is `UnexpectedEof` without
//! an OS read.
//!
//! The WAL, the manifest and every other file are opened as by [`StdFs`].

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use gluon_sys::{AlignedBuf, Alignment};

use super::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};

/// Real files through `std::fs`. Appends are buffered in user space up to
/// 1 MiB; [`WritableFile::flush`] hands the buffer to the kernel in one
/// `write(2)`, [`WritableFile::sync`] does the same and then syncs, and
/// dropping a writer flushes it (errors ignored). An append that fills the
/// buffer writes it out first, and one of 1 MiB or more goes straight to
/// the kernel.
#[derive(Debug, Default, Clone, Copy)]
pub struct StdFs;

const WRITE_BUFFER: usize = 1 << 20;

/// The alignments [`StdFs::uncached_with_alignment`] accepts: those
/// `gluon_sys::io_alignment` can report.
const OVERRIDE_RANGE: std::ops::RangeInclusive<usize> = 512..=65536;

impl StdFs {
    /// Real files whose table reads and writes bypass the OS page
    /// cache: `F_NOCACHE` on macOS, `O_DIRECT` reads (or
    /// `posix_fadvise(DONTNEED)` after each read, where `O_DIRECT` cannot
    /// be opened) on Linux. Every byte read or written is the same as
    /// through [`StdFs`].
    ///
    /// Table files are the ones named `*.gtb`; their reads are aligned to the
    /// alignment detected for each file when it is opened. The WAL and the
    /// manifest are opened as by [`StdFs`].
    pub fn uncached() -> Arc<dyn Fs> {
        Arc::new(UncachedStdFs { alignment: None })
    }

    /// As [`StdFs::uncached`], with the alignment of uncached reads set
    /// explicitly instead of detected, for tests and unusual devices. Each
    /// uncached read of `[off, off + len)` reads `[floor(off, a.offset),
    /// ceil(off + len, a.offset))` into a buffer aligned to `a.memory`.
    ///
    /// Either field not a power of two (0 included), or outside
    /// 512..=65,536 (the range `gluon_sys::io_alignment` reports), is an
    /// `InvalidInput` error.
    pub fn uncached_with_alignment(alignment: Alignment) -> io::Result<Arc<dyn Fs>> {
        let valid = |v: usize| v.is_power_of_two() && OVERRIDE_RANGE.contains(&v);
        if !valid(alignment.offset) || !valid(alignment.memory) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "alignment {alignment:?}: each field must be a power of two in \
                     {}..={}",
                    OVERRIDE_RANGE.start(),
                    OVERRIDE_RANGE.end()
                ),
            ));
        }
        Ok(Arc::new(UncachedStdFs {
            alignment: Some(alignment),
        }))
    }

    /// The alignment [`StdFs::uncached`] detects for files at `path` (a
    /// directory or a file), for a benchmark's meta line or a log:
    /// `gluon_sys::io_alignment` on macOS and Linux, 4 KiB elsewhere.
    pub fn io_alignment(path: &Path) -> io::Result<Alignment> {
        Ok(detect(&File::open(path)?))
    }

    fn create_file(path: &Path, uncached: bool) -> io::Result<Box<dyn WritableFile>> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        if uncached {
            bypass_page_cache(&file)?;
        }
        Ok(Box::new(StdWritable {
            file,
            buf: Vec::with_capacity(64 << 10),
            len: 0,
            uncached,
        }))
    }

    fn open_file(path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Arc::new(StdReadable { file, len }))
    }

    /// Opens a table file for [`StdFs::uncached`]: around the page cache,
    /// with aligned reads (`alignment`, or detected on the file).
    fn open_table(path: &Path, alignment: Option<Alignment>) -> io::Result<Arc<dyn ReadableFile>> {
        let (file, direct) = open_uncached(path)?;
        let len = file.metadata()?.len();
        let align = alignment.unwrap_or_else(|| detect(&file));
        Ok(Arc::new(AlignedReadable {
            file,
            len,
            align,
            direct,
        }))
    }
}

/// The alignment of direct I/O on `file`'s file system.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn detect(file: &File) -> Alignment {
    gluon_sys::io_alignment(file.as_fd())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn detect(_file: &File) -> Alignment {
    Alignment {
        offset: 4096,
        memory: 4096,
    }
}

/// Linux: opens `path` with `O_DIRECT`; if that fails, opens it normally
/// (each read then drops its pages instead). Returns whether it is direct.
#[cfg(target_os = "linux")]
fn open_uncached(path: &Path) -> io::Result<(File, bool)> {
    match gluon_sys::open_direct(path) {
        Ok(f) => Ok((f, true)),
        Err(_) => Ok((File::open(path)?, false)),
    }
}

/// Elsewhere: opens `path` and bypasses the page cache where the platform
/// has a per-descriptor flag (macOS `F_NOCACHE`).
#[cfg(not(target_os = "linux"))]
fn open_uncached(path: &Path) -> io::Result<(File, bool)> {
    let file = File::open(path)?;
    bypass_page_cache(&file)?;
    Ok((file, false))
}

/// Whether `path` names a table file, the only files [`StdFs::uncached`]
/// opens uncached.
fn is_table(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gtb")
}

/// macOS: sets `F_NOCACHE` on `file`'s descriptor.
#[cfg(target_os = "macos")]
fn bypass_page_cache(file: &File) -> io::Result<()> {
    gluon_sys::set_nocache(file.as_fd(), true)
}

/// Elsewhere there is no per-descriptor flag; Linux drops pages after each
/// read and sync instead (`drop_cached`).
#[cfg(not(target_os = "macos"))]
fn bypass_page_cache(_file: &File) -> io::Result<()> {
    Ok(())
}

/// Linux: drops the clean cached pages of `len` bytes at `offset` (`len`
/// 0: to the end of the file). Advisory, so a failure is ignored: it
/// changes no byte read or written, only what the page cache keeps.
#[cfg(target_os = "linux")]
fn drop_cached(file: &File, offset: u64, len: u64) {
    let _ = gluon_sys::drop_cached(file.as_fd(), offset, len);
}

#[cfg(not(target_os = "linux"))]
fn drop_cached(_file: &File, _offset: u64, _len: u64) {}

#[derive(Debug)]
struct StdWritable {
    file: File,
    buf: Vec<u8>,
    len: u64,
    /// A table file created through [`StdFs::uncached`].
    uncached: bool,
}

impl StdWritable {
    /// Writes the buffer out. The buffer is emptied even if the write
    /// fails: its bytes may then be partly in the file, and writing them
    /// again (a retry, or the drop) would put a second copy after them. A
    /// failed write leaves the file in an unknown state, so the caller
    /// abandons it (the engine poisons the store).
    fn write_buf(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let r = self.file.write_all(&self.buf);
        self.buf.clear();
        r
    }
}

impl WritableFile for StdWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        if self.buf.len() + data.len() > WRITE_BUFFER {
            self.write_buf()?;
        }
        if data.len() >= WRITE_BUFFER {
            self.file.write_all(data)?;
        } else {
            self.buf.extend_from_slice(data);
        }
        self.len += data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.write_buf()
    }

    fn sync(&mut self) -> io::Result<()> {
        self.write_buf()?;
        // On Apple platforms std issues F_FULLFSYNC here, which is what
        // reaches stable media; plain fsync does not.
        self.file.sync_data()?;
        if self.uncached {
            drop_cached(&self.file, 0, 0);
        }
        Ok(())
    }

    /// `gluon_sys::preallocate`: `ftruncate` and `F_PREALLOCATE` on macOS,
    /// `fallocate(2)` on Linux, `Unsupported` elsewhere.
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        if self.len != 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        gluon_sys::preallocate(&self.file, len)?;
        // Writes go to the file position, which the call left at 0.
        self.file.seek(SeekFrom::Start(len))?;
        self.len = len;
        Ok(())
    }

    fn len(&self) -> u64 {
        self.len
    }
}

impl Drop for StdWritable {
    /// Hands what is still buffered to the kernel, ignoring errors, as
    /// `std::io::BufWriter` does. Nothing relies on it for durability.
    fn drop(&mut self) {
        let _ = self.write_buf();
    }
}

#[derive(Debug)]
struct StdReadable {
    file: File,
    len: u64,
}

impl ReadableFile for StdReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.file.read_exact_at(buf, offset)
    }
    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        let any = Alignment {
            offset: 1,
            memory: 1,
        };
        gluon_sys::pread_split(self.file.as_fd(), offset, head, out, len, any)
    }
    fn len(&self) -> u64 {
        self.len
    }
}

/// A table file opened through [`StdFs::uncached`]: every read is one
/// aligned OS read (see the module notes).
#[derive(Debug)]
struct AlignedReadable {
    file: File,
    /// The file's length at open; tables do not change once written.
    len: u64,
    align: Alignment,
    /// Opened with `O_DIRECT` (Linux). Otherwise, on Linux, each read is
    /// followed by `posix_fadvise(DONTNEED)` on the range it read.
    direct: bool,
}

impl AlignedReadable {
    /// Reads `[offset, offset + len)` (`len > 0`, inside the file) as one
    /// OS read of `[floor(offset, A), ceil(offset + len, A))` into a
    /// buffer aligned to `M`: `spare` if it is large enough and aligned
    /// enough, else a fresh one of exactly that size. Returns the buffer
    /// and where the range starts in it.
    fn read_aligned(
        &self,
        offset: u64,
        len: usize,
        spare: Option<AlignedBuf>,
    ) -> io::Result<(AlignedBuf, usize)> {
        let eof = || {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "read of {len} B at {offset} past the end of a {} B file",
                    self.len
                ),
            )
        };
        let end = u64::try_from(len)
            .ok()
            .and_then(|l| offset.checked_add(l))
            .filter(|&e| e <= self.len)
            .ok_or_else(eof)?;
        // Powers of two (checked by the override, guaranteed by detection).
        let a = self.align.offset as u64;
        let lo = offset & !(a - 1);
        // `end <= self.len`, a file length, so far below `u64::MAX`.
        let hi = end.checked_add(a - 1).ok_or_else(eof)? & !(a - 1);
        let too_big = |_| io::Error::new(io::ErrorKind::InvalidInput, "read larger than memory");
        let n = usize::try_from(hi - lo).map_err(too_big)?;
        let need = usize::try_from(end - lo).map_err(too_big)?;
        let mem = self.align.memory;
        // One OS read; it comes back short only at the end of the file,
        // past `need`. A short count short of `need` is continued only
        // from a position that keeps offset and buffer aligned.
        let step = self.align.offset.max(mem);
        let buf = match spare {
            // A reused buffer is already initialised: read straight into it.
            Some(mut b) if b.len() >= n && b.align() >= mem => {
                let got = fill_aligned(need, step, |got| {
                    gluon_sys::pread(self.file.as_fd(), &mut b[got..n], lo + got as u64)
                });
                self.after_read(lo, n);
                if got? < need {
                    return Err(eof());
                }
                b
            }
            // A fresh one is not zero-filled first: the read fills it from the
            // front, and `finish` zeroes whatever the end of the file left
            // unread past `need`. A failed or short read drops it without
            // exposing a byte.
            _ => {
                let mut rb = AlignedBuf::for_read(n, mem)?;
                // `got` is `rb.filled()`: the buffer is filled only here.
                let got = fill_aligned(need, step, |got| {
                    rb.pread(self.file.as_fd(), lo + got as u64)
                });
                self.after_read(lo, n);
                if got? < need {
                    return Err(eof());
                }
                rb.finish(need)?
            }
        };
        Ok((buf, (offset - lo) as usize))
    }

    /// Whether a read of `buf.len()` bytes at `offset` into `buf` is
    /// already aligned: the offset and the length multiples of
    /// the offset alignment, the address a multiple of the memory
    /// alignment. Such a read needs no buffer of its own.
    fn is_aligned(&self, offset: u64, buf: &[u8]) -> bool {
        let a = self.align.offset;
        offset.is_multiple_of(a as u64)
            && buf.len().is_multiple_of(a)
            && buf.as_ptr().addr().is_multiple_of(self.align.memory)
    }

    /// [`ReadableFile::read_exact_at`] of an aligned read (see
    /// [`AlignedReadable::is_aligned`]): one OS read straight into `buf`,
    /// with no buffer of its own and no copy. The read is the
    /// one [`AlignedReadable::read_aligned`] would issue, `[offset, offset +
    /// len)`; a range past the end of the file is `UnexpectedEof` before any
    /// read, and a short count is `UnexpectedEof` after it.
    fn read_direct(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let len = buf.len();
        let eof = || {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "read of {len} B at {offset} past the end of a {} B file",
                    self.len
                ),
            )
        };
        u64::try_from(len)
            .ok()
            .and_then(|l| offset.checked_add(l))
            .filter(|&e| e <= self.len)
            .ok_or_else(eof)?;
        let step = self.align.offset.max(self.align.memory);
        let got = fill_aligned(len, step, |got| {
            gluon_sys::pread(self.file.as_fd(), &mut buf[got..], offset + got as u64)
        });
        self.after_read(offset, len);
        if got? < len {
            return Err(eof());
        }
        Ok(())
    }

    /// After an OS read of `[lo, lo + n)`: drops the range's cached pages
    /// unless the file was opened `O_DIRECT`. Runs whether the read
    /// succeeded or not.
    fn after_read(&self, lo: u64, n: usize) {
        if !self.direct {
            drop_cached(&self.file, lo, n as u64);
        }
    }
}

/// Issues `read(got)` (one OS read at byte `got` of the aligned range,
/// returning the count) until `need` bytes are read, the file ends (a
/// count of 0), or a count leaves `got` off a multiple of `step`, from
/// which a continued read would be unaligned. Returns the bytes read.
fn fill_aligned(
    need: usize,
    step: usize,
    mut read: impl FnMut(usize) -> io::Result<usize>,
) -> io::Result<usize> {
    let mut got = 0;
    while got < need {
        let r = read(got)?;
        if r == 0 {
            break;
        }
        got += r;
        if got % step != 0 {
            break;
        }
    }
    Ok(got)
}

impl ReadableFile for AlignedReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.is_aligned(offset, buf) {
            return self.read_direct(offset, buf);
        }
        let (b, start) = self.read_aligned(offset, buf.len(), None)?;
        buf.copy_from_slice(&b[start..start + buf.len()]);
        Ok(())
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        if len == 0 {
            return BlockBuf::new(AlignedBuf::zeroed(0, 1)?, 0, 0);
        }
        let (b, start) = self.read_aligned(offset, len, spare.map(BlockBuf::into_inner))?;
        BlockBuf::new(b, start, len)
    }

    /// An aligned range (the offset, both lengths and `head`'s address) is
    /// read straight into `head` and `out`, in one OS read: the one
    /// [`AlignedReadable::read_aligned`] would issue. Any other is read as a
    /// block and copied.
    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        out.clear();
        let n = head.len().checked_add(len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "read larger than memory")
        })?;
        if !self.is_aligned(offset, head) || !len.is_multiple_of(self.align.offset) {
            let b = self.read_block(offset, n, None)?;
            return super::split_block(&b, head, out);
        }
        // Checked before a buffer is made, as every read here.
        u64::try_from(n)
            .ok()
            .and_then(|n| offset.checked_add(n))
            .filter(|&e| e <= self.len)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "read of {n} B at {offset} past the end of a {} B file",
                        self.len
                    ),
                )
            })?;
        let r = gluon_sys::pread_split(self.file.as_fd(), offset, head, out, len, self.align);
        self.after_read(offset, n);
        r
    }

    fn len(&self) -> u64 {
        self.len
    }
}

impl Fs for StdFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        fs::create_dir_all(path)
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        match fs::create_dir(path) {
            Ok(()) => Ok(()),
            // `mkdir` of a root may fail other than with `EEXIST` (`EISDIR`
            // on macOS), and of a file with `EEXIST`: only a directory
            // already there is `AlreadyExists`.
            Err(_) if path.is_dir() => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{}: directory exists", path.display()),
            )),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(io::Error::other(format!(
                "{}: exists and is not a directory",
                path.display()
            ))),
            Err(e) => Err(e),
        }
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        fs::remove_dir(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        StdFs::create_file(path, false)
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        StdFs::open_file(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        fs::rename(from, to)
    }

    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        fs::hard_link(from, to)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        fs::remove_file(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        let mut out = Vec::new();
        for e in fs::read_dir(dir)? {
            if let Some(name) = e?.file_name().to_str() {
                out.push(name.to_owned());
            }
        }
        out.sort();
        Ok(out)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        // fsync through a read-only descriptor flushes the file's dirty pages
        // whoever wrote them (POSIX; Linux and Apple platforms honour it).
        File::open(path)?.sync_data()
    }

    fn nonce(&self) -> u64 {
        // Drawn from the OS random source (`getrandom`). Zero is what an
        // unwritten header reads as, so a zero draw (probability 2^-64) is
        // drawn again. `Fs::nonce` is infallible, and a store must not get a
        // predictable identity, so an unavailable OS source panics.
        loop {
            match getrandom::u64() {
                Ok(0) => continue,
                Ok(n) => return n,
                Err(e) => panic!("StdFs::nonce: the OS random source failed: {e}"),
            }
        }
    }

    /// An exclusive `File::try_lock` (`flock(LOCK_EX | LOCK_NB)`
    /// on unix) on `path`, created if missing and never truncated or
    /// deleted. The lock belongs to the open file description, so a second
    /// lock from this process conflicts as one from another process does. A
    /// held lock is an [`io::ErrorKind::WouldBlock`] error. The guard keeps
    /// the file open; on drop it unlocks the file explicitly (a spawned
    /// child may still hold a copy of the descriptor, see `StdLock`) and
    /// closes it, and the OS releases it when the process dies.
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        Ok(Box::new(StdLock::acquire(path, true)?))
    }

    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        Ok(Box::new(StdLock::acquire(path, false)?))
    }

    /// A monotonic clock (`Instant`), the only clock the
    /// store reads.
    fn io_clock(&self) -> Option<Arc<dyn super::IoClock>> {
        Some(Arc::new(InstantClock::new()))
    }
}

/// [`StdFs`]'s I/O clock, nanoseconds since it was made.
#[derive(Debug)]
struct InstantClock {
    origin: std::time::Instant,
}

impl InstantClock {
    fn new() -> InstantClock {
        InstantClock {
            origin: std::time::Instant::now(),
        }
    }
}

impl super::IoClock for InstantClock {
    fn now_ns(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}

/// A lock held by [`StdFs::lock`]: the locked file, open. Dropping it
/// unlocks the file, then closes it.
///
/// The explicit unlock matters: the `flock` lock belongs to the open file
/// description, and closing our descriptor releases it only if it was the
/// last one. A child process spawned by any thread of this process holds a
/// copy of every descriptor from `fork`/`clone` until its `exec` closes the
/// close-on-exec ones (with glibc's `posix_spawn` only the spawning thread
/// waits for that), so a close alone could leave the store locked after
/// `Db::close` returned. `flock(LOCK_UN)` releases the lock of the
/// description whatever other descriptors refer to it.
#[derive(Debug)]
struct StdLock {
    file: File,
}

impl Drop for StdLock {
    fn drop(&mut self) {
        // An error leaves the lock to the close that follows.
        let _ = self.file.unlock();
    }
}

impl StdLock {
    /// Locks the file at `path`, creating it if `create`; without
    /// `create` it is opened for reading
    /// only, and a missing file is `NotFound`.
    fn acquire(path: &Path, create: bool) -> io::Result<StdLock> {
        let file = OpenOptions::new()
            .read(true)
            .write(create)
            .create(create)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(StdLock { file }),
            Err(TryLockError::WouldBlock) => Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!("{} is locked by another holder", path.display()),
            )),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }
}

impl FileLock for StdLock {}

/// [`StdFs`] with table files read and written around the OS page cache,
/// and read aligned; see [`StdFs::uncached`] and the module notes. Every
/// other call is [`StdFs`]'s.
#[derive(Debug, Default, Clone, Copy)]
struct UncachedStdFs {
    /// The override; `None` detects per table file at open.
    alignment: Option<Alignment>,
}

impl Fs for UncachedStdFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        StdFs.create_dir_all(path)
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        StdFs.create_dir(path)
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        StdFs.remove_dir(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        StdFs::create_file(path, is_table(path))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        if is_table(path) {
            StdFs::open_table(path, self.alignment)
        } else {
            StdFs::open_file(path)
        }
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        StdFs.rename(from, to)
    }

    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        StdFs.hard_link(from, to)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        StdFs.remove(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        StdFs.list(dir)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        StdFs.sync_dir(dir)
    }

    fn exists(&self, path: &Path) -> bool {
        StdFs.exists(path)
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        StdFs.sync_file(path)
    }

    fn nonce(&self) -> u64 {
        StdFs.nonce()
    }

    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        StdFs.lock(path)
    }

    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        StdFs.lock_existing(path)
    }

    fn io_clock(&self) -> Option<Arc<dyn super::IoClock>> {
        StdFs.io_clock()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory under the system temp dir, removed on drop.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let p = std::env::temp_dir().join(format!(
                "gluon-std-fs-{tag}-{}-{:016x}",
                std::process::id(),
                StdFs.nonce()
            ));
            fs::create_dir_all(&p).unwrap();
            Scratch(p)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Failure 2 of the Linux gate: `flock` locks belong to the open file
    /// description, and a child process spawned by another thread holds a
    /// copy of every descriptor from `fork` (or `clone`) until its `exec`
    /// closes them. Dropping the guard while such a copy exists must still
    /// release the lock, or `Db::close` returns with the store locked. A
    /// `try_clone` (`dup`) of the guard's descriptor stands in for the
    /// child's copy.
    #[test]
    fn dropping_the_guard_releases_the_lock_while_a_duplicate_descriptor_is_open() {
        let d = Scratch::new("lock-dup");
        let path = d.0.join("LOCK");
        let held = StdLock::acquire(&path, true).unwrap();
        let dup = held.file.try_clone().unwrap();
        let busy = StdFs.lock(&path).unwrap_err();
        assert_eq!(busy.kind(), io::ErrorKind::WouldBlock);
        drop(held);
        let again = StdFs.lock(&path);
        assert!(
            again.is_ok(),
            "lock after the guard dropped, a duplicate still open: {:?}",
            again.err()
        );
        drop(dup);
    }
}
