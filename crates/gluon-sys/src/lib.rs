//! The OS calls the Gluon storage engine needs that `std` does not offer
//! (slice 012). Every `unsafe` block lives here, with a `// SAFETY:`
//! comment.
//!
//! macOS: `F_NOCACHE` turns the unified buffer cache off for I/O through
//! one descriptor. The flag cannot be read back with a dedicated `fcntl`
//! command, but `F_GETFL` reports it as the `FNOCACHE` bit (`0x40000`,
//! checked on Darwin 27), which [`nocache`] exposes so tests can assert it.
//!
//! RED STUB (slice 012 red commit): every body is `todo!()`.

#[cfg(target_os = "macos")]
use std::io;
#[cfg(target_os = "macos")]
use std::os::fd::{BorrowedFd, RawFd};
#[cfg(target_os = "macos")]
use std::path::PathBuf;

// RED STUB (slice 012): the bodies call `libc::fcntl`.
#[cfg(unix)]
use libc as _;

/// Sets (`on = true`) or clears `F_NOCACHE` on `fd`: reads and writes
/// through it bypass the OS page cache.
#[cfg(target_os = "macos")]
pub fn set_nocache(fd: BorrowedFd<'_>, on: bool) -> io::Result<()> {
    let _ = (fd, on);
    todo!("slice 012: fcntl(fd, F_NOCACHE, on)")
}

/// Whether `F_NOCACHE` is set on the open descriptor `fd`
/// (`fcntl(fd, F_GETFL) & FNOCACHE`). An fd that is not open is an error.
///
/// Takes a raw fd because tests look up descriptors they do not own (the
/// ones an `Fs` opened); `F_GETFL` only reads the descriptor's flags.
#[cfg(target_os = "macos")]
pub fn nocache(fd: RawFd) -> io::Result<bool> {
    let _ = fd;
    todo!("slice 012: fcntl(fd, F_GETFL) & FNOCACHE")
}

/// The path of the file open on `fd` (`fcntl(fd, F_GETPATH)`). An fd that
/// is not open is an error.
#[cfg(target_os = "macos")]
pub fn fd_path(fd: RawFd) -> io::Result<PathBuf> {
    let _ = fd;
    todo!("slice 012: fcntl(fd, F_GETPATH, buf)")
}
