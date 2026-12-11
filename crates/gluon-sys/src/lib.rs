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

#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::io;
#[cfg(target_os = "macos")]
use std::os::fd::RawFd;
#[cfg(any(target_os = "macos", target_os = "linux"))]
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
