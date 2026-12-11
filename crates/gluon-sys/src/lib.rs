//! The OS calls the Gluon storage engine needs that `std` does not offer
//! (slice 012). Every `unsafe` block lives here, with a `// SAFETY:`
//! comment.
//!
//! macOS: `F_NOCACHE` turns the unified buffer cache off for I/O through
//! one descriptor. The flag cannot be read back with a dedicated `fcntl`
//! command, but `F_GETFL` reports it as the `FNOCACHE` bit (`0x40000`,
//! checked on Darwin 27), which [`nocache`] exposes so tests can assert it.
//!
//! Linux: no `O_DIRECT` (it needs aligned buffers, offsets and lengths,
//! which the engine's reads do not have yet). [`drop_cached`] instead asks
//! the kernel to drop a range's clean pages (`posix_fadvise(DONTNEED)`),
//! which the uncached `StdFs` calls after each table read and after each
//! table sync. The kernel drops only whole pages inside the range, so a
//! drop over one unaligned ~4 KiB block mostly drops nothing; only the
//! whole-file drop after a sync is reliably effective. This is not
//! equivalent to direct I/O.
//!
//! Slice 015 adds aligned uncached reads:
//!
//! - [`io_alignment`] detects the offset and memory alignment that direct
//!   I/O needs on a file's file system (a derived parameter, §0.1).
//! - [`AlignedBuf`] is a zero-filled buffer at an aligned address; it
//!   derefs to `[u8]`.
//! - [`pread`] is the positional read the uncached `StdFs` issues for its
//!   table reads. [`record_preads`] records the calls the current thread
//!   makes through it (offset, length and buffer address): that is how the
//!   tests observe that every uncached read reaching the OS is aligned.

use std::io;
use std::ops::{Deref, DerefMut};
#[cfg(target_os = "macos")]
use std::os::fd::RawFd;
#[cfg(unix)]
use std::os::fd::{AsRawFd, BorrowedFd};
#[cfg(target_os = "macos")]
use std::path::PathBuf;

// Other unix targets have no call here yet.
#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
use libc as _;

/// `FNOCACHE` in `<sys/fcntl.h>`: the `F_GETFL` bit that reports
/// `F_NOCACHE`. Not exported by `libc`.
#[cfg(target_os = "macos")]
const FNOCACHE: libc::c_int = 0x40000;

/// Sets (`on = true`) or clears `F_NOCACHE` on `fd`: reads and writes
/// through it bypass the OS page cache.
#[cfg(target_os = "macos")]
pub fn set_nocache(fd: BorrowedFd<'_>, on: bool) -> io::Result<()> {
    // SAFETY: `fd` is a descriptor borrowed open for this call. `F_NOCACHE`
    // takes one `int` argument and only changes the descriptor's caching
    // flag; no memory is passed to the kernel.
    let r = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_NOCACHE, libc::c_int::from(on)) };
    if r == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Whether `F_NOCACHE` is set on the open descriptor `fd`
/// (`fcntl(fd, F_GETFL) & FNOCACHE`). An fd that is not open is an error.
///
/// Takes a raw fd because tests look up descriptors they do not own (the
/// ones an `Fs` opened); `F_GETFL` only reads the descriptor's flags.
#[cfg(target_os = "macos")]
pub fn nocache(fd: RawFd) -> io::Result<bool> {
    // SAFETY: `F_GETFL` takes no argument and only reads the descriptor's
    // status flags; no memory is passed. An fd that is not open (or any
    // other int) makes it fail with `EBADF`, which is returned as an error.
    let r = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if r == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(r & FNOCACHE != 0)
}

/// The path of the file open on `fd` (`fcntl(fd, F_GETPATH)`). An fd that
/// is not open is an error.
#[cfg(target_os = "macos")]
pub fn fd_path(fd: RawFd) -> io::Result<PathBuf> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    // `F_GETPATH` writes at most `MAXPATHLEN` (= `PATH_MAX`, 1024) bytes,
    // NUL included.
    let mut buf = [0u8; libc::PATH_MAX as usize];
    // SAFETY: `buf` is a live, writable buffer of `PATH_MAX` bytes, which is
    // `MAXPATHLEN`, the most `F_GETPATH` writes. The kernel does not keep
    // the pointer after the call returns. A bad fd fails with `EBADF` and
    // writes nothing.
    let r = unsafe { libc::fcntl(fd, libc::F_GETPATH, buf.as_mut_ptr()) };
    if r == -1 {
        return Err(io::Error::last_os_error());
    }
    let len = buf
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| io::Error::other("F_GETPATH returned no NUL terminator"))?;
    Ok(PathBuf::from(OsStr::from_bytes(&buf[..len])))
}

/// Asks the kernel to drop the clean cached pages of `len` bytes at
/// `offset` of `fd` (`posix_fadvise(POSIX_FADV_DONTNEED)`); `len = 0`
/// means to the end of the file. Advisory: dirty pages stay until written
/// back, and only pages wholly inside the range are dropped.
#[cfg(target_os = "linux")]
pub fn drop_cached(fd: BorrowedFd<'_>, offset: u64, len: u64) -> io::Result<()> {
    let bad = |_| io::Error::from(io::ErrorKind::InvalidInput);
    let offset = libc::off_t::try_from(offset).map_err(bad)?;
    let len = libc::off_t::try_from(len).map_err(bad)?;
    // SAFETY: `fd` is a descriptor borrowed open for this call.
    // `posix_fadvise` takes only integers and changes no memory of this
    // process; it returns an error number instead of setting `errno`.
    let r = unsafe { libc::posix_fadvise(fd.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED) };
    if r != 0 {
        return Err(io::Error::from_raw_os_error(r));
    }
    Ok(())
}

/// The alignment that direct (uncached) I/O needs on one file system
/// (slice 015). Both values are powers of two; [`io_alignment`] returns
/// values in 512 B..=64 KiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Alignment {
    /// File offsets and lengths of uncached reads are multiples of this.
    pub offset: usize,
    /// Uncached reads land in buffers whose address is a multiple of this.
    pub memory: usize,
}

/// The alignment direct I/O needs on the file system of `fd`, a file or a
/// directory (slice 015, requirement 1):
///
/// - Linux: `statx` `STATX_DIOALIGN` (`dio_offset_align`,
///   `dio_mem_align`); if unavailable, the device's logical block size
///   (`BLKSSZGET`); else 4,096.
/// - macOS: `fstatfs` `f_bsize` for the offset, `sysconf(_SC_PAGESIZE)`
///   for the memory alignment.
///
/// Never fails: a probe that fails falls back. Both fields are powers of
/// two in 512..=65,536.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn io_alignment(fd: BorrowedFd<'_>) -> Alignment {
    let _ = fd.as_raw_fd();
    todo!("slice 015: io_alignment")
}

/// A zero-filled heap buffer whose address is a multiple of its alignment
/// (slice 015). Derefs to `[u8]` of exactly the length asked for. `Send`
/// and `Sync`, so a cached block can hold one.
#[derive(Debug)]
pub struct AlignedBuf {
    len: usize,
    align: usize,
}

impl AlignedBuf {
    /// `len` zero bytes at an address that is a multiple of `align`.
    /// `align` must be a power of two, and `len` rounded up to `align`
    /// must fit in an `isize`; otherwise this is an `InvalidInput` error,
    /// not a panic. `len = 0` is allowed.
    pub fn zeroed(len: usize, align: usize) -> io::Result<AlignedBuf> {
        let _ = (len, align);
        todo!("slice 015: AlignedBuf::zeroed")
    }

    /// The alignment the buffer was allocated with.
    pub fn align(&self) -> usize {
        let _ = self.len;
        self.align
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        todo!("slice 015: AlignedBuf::deref")
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        todo!("slice 015: AlignedBuf::deref_mut")
    }
}

/// One call made through [`pread`], as [`record_preads`] records it: what
/// the kernel was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pread {
    /// The descriptor read.
    pub fd: i32,
    /// The file offset asked for.
    pub offset: u64,
    /// The length asked for (`buf.len()`), not the count returned.
    pub len: usize,
    /// The buffer's address.
    pub addr: usize,
}

/// One `pread(2)` of up to `buf.len()` bytes at `offset` of `fd`; returns
/// the count read, which is short only at the end of the file (0 at or
/// past it). An offset that does not fit `off_t` is an error.
///
/// While [`record_preads`] runs on this thread, the call is recorded.
#[cfg(unix)]
pub fn pread(fd: BorrowedFd<'_>, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let _ = (fd.as_raw_fd(), buf, offset);
    todo!("slice 015: pread")
}

/// Runs `f` and returns its result with every [`pread`] this thread made
/// while it ran, in order. Calls made by other threads are not recorded.
pub fn record_preads<T>(f: impl FnOnce() -> T) -> (T, Vec<Pread>) {
    let _ = f;
    todo!("slice 015: record_preads")
}
