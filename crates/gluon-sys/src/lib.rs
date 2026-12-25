//! The OS calls the Gluon storage engine needs that `std` does not offer.
//! Every `unsafe` block lives here, with a `// SAFETY:` comment.
//!
//! macOS: `F_NOCACHE` turns the unified buffer cache off for I/O through
//! one descriptor. The flag cannot be read back with a dedicated `fcntl`
//! command, but `F_GETFL` reports it as the `FNOCACHE` bit (`0x40000`,
//! checked on Darwin 27), which [`nocache`] exposes so tests can assert it.
//!
//! Linux: [`drop_cached`] asks the kernel to drop a range's clean pages
//! (`posix_fadvise(DONTNEED)`); it drops only whole pages inside the
//! range. The uncached `StdFs` opens table files for reading with `O_DIRECT`
//! ([`open_direct`]) and reads them aligned; it falls back to `drop_cached`
//! after each (now aligned, so effective) read where `O_DIRECT` cannot be
//! opened, and after each table sync.
//!
//! [`preallocate`] takes disk space for a new file without writing it
//! (macOS `F_PREALLOCATE`, Linux `fallocate(2)`).
//!
//! Aligned uncached reads:
//!
//! - [`io_alignment`] detects the offset and memory alignment that direct
//!   I/O needs on a file's file system (a derived parameter).
//! - [`AlignedBuf`] is a buffer at an aligned address; it derefs to
//!   `[u8]`. It can be made without zero-filling: by copying
//!   ([`AlignedBuf::copy_from`]) or by reading into a [`ReadBuf`]
//!   ([`AlignedBuf::for_read`]), which keeps every byte that was never written
//!   out of reach of safe code.
//! - [`SharedBuf`] is immutable bytes shared by a reference count kept in the
//!   same allocation, after the bytes: what the block cache holds for a data
//!   block. It can take over an [`AlignedBuf`] with room for the count
//!   ([`SharedBuf::adopt`]), so a block read into a buffer of exactly its
//!   framed length is cached with no copy.
//! - [`pread`] is the positional read the uncached `StdFs` issues for its
//!   table reads. [`record_preads`] records the calls the current thread
//!   makes through it (offset, length and buffer address): that is how the
//!   tests observe that every uncached read reaching the OS is aligned.
//! - [`pread_split`] reads a range into two places at once, the second a
//!   `Vec` it returns: a large value lands in the caller's memory.
//!
//! [`WiredFrames`] is an arena of 4 KiB cache frames wired with `mlock` slab
//! by slab (macOS); [`PageFrame`] is the engine's 8-byte cache frame (an arena
//! frame or a boxed one); [`vm_wired`] is the test oracle that reads a range's
//! wired state from `mach_vm_region` (macOS).

use std::alloc::Layout;
use std::cell::RefCell;
use std::io;
use std::ops::{Deref, DerefMut};
#[cfg(target_os = "macos")]
use std::os::fd::RawFd;
#[cfg(unix)]
use std::os::fd::{AsRawFd, BorrowedFd};
#[cfg(target_os = "macos")]
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

mod free_list;
pub mod staging;

/// The atomics `free_list.rs` names: `models/` compiles that file with
/// loom's in their place.
mod sync {
    pub(crate) use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
}

use free_list::FreeList;
pub use staging::{SlotGuard, StagingSlots};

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

/// Opens `path` read-only with `O_DIRECT`: reads through the descriptor
/// bypass the page cache, and each must be aligned (offset, length and
/// buffer) as [`io_alignment`] reports. Fails where the file system does
/// not support direct I/O (`EINVAL`, on older `tmpfs` for one).
#[cfg(target_os = "linux")]
pub fn open_direct(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Makes the empty file `file` `len` bytes long, reading as zeros, with disk
/// blocks allocated for all of them and none written (on HFS+ the sync still
/// writes them). Durable after a sync of the file. The file position does not move.
///
/// Where the system or the file system cannot do it (`EOPNOTSUPP`, `ENOTSUP`,
/// `EINVAL`, `ENOSYS`), or says it did and the file holds fewer blocks (ZFS
/// on Linux only checks that the space is free), the error is of kind
/// `Unsupported` and the file is empty again. Too little space is
/// `StorageFull`; the file may then hold part of it.
#[cfg(unix)]
pub fn preallocate(file: &std::fs::File, len: u64) -> io::Result<()> {
    match allocate(file, len) {
        Ok(()) if holds(file, len)? => Ok(()),
        Ok(()) => {
            file.set_len(0)?;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the file system did not allocate the blocks",
            ))
        }
        Err(e) if not_supported(&e) => {
            file.set_len(0)?;
            Err(io::Error::new(io::ErrorKind::Unsupported, e))
        }
        Err(e) => Err(e),
    }
}

/// Whether `file` has blocks for `len` bytes.
#[cfg(unix)]
fn holds(file: &std::fs::File, len: u64) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    // `st_blocks` counts 512-byte units on every platform here.
    Ok(file.metadata()?.blocks().saturating_mul(512) >= len)
}

#[cfg(unix)]
fn not_supported(e: &io::Error) -> bool {
    // `EOPNOTSUPP` and `ENOTSUP` are one number on Linux, two on macOS.
    e.kind() == io::ErrorKind::Unsupported
        || [libc::EOPNOTSUPP, libc::ENOTSUP, libc::EINVAL, libc::ENOSYS]
            .iter()
            .any(|&c| e.raw_os_error() == Some(c))
}

/// APFS, where each step of this order matters:
///
/// - The length goes first. Blocks preallocated in an empty file are filled
///   with zeros by the sync once `ftruncate` takes them into the file.
/// - `F_ALLOCATEPERSIST`: without it the blocks are given back when the
///   volume is next mounted, and the file keeps its length.
/// - The last byte of the length goes last, so a crash in between never
///   leaves a file of `len` bytes without its blocks.
///
/// HFS+ has no sparse files: `ftruncate` itself allocates the blocks, so the
/// second step is skipped (it would take as many again), and the sync writes
/// the zeros whatever the order.
#[cfg(target_os = "macos")]
fn allocate(file: &std::fs::File, len: u64) -> io::Result<()> {
    let bytes = libc::off_t::try_from(len).map_err(|_| io::ErrorKind::Unsupported)?;
    let short = len.saturating_sub(1);
    file.set_len(short)?;
    if !holds(file, short)? {
        let mut store = libc::fstore_t {
            // All of it or nothing.
            fst_flags: libc::F_ALLOCATEALL | libc::F_ALLOCATEPERSIST,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: bytes,
            fst_bytesalloc: 0,
        };
        // SAFETY: the descriptor is open for as long as `file` is borrowed.
        // `F_PREALLOCATE` reads and writes one `fstore_t` through the
        // pointer, which is valid and exclusive for the call.
        let r = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &raw mut store) };
        if r == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    file.set_len(len)
}

/// Mode 0 allocates the blocks and extends the file. Not `posix_fallocate`,
/// which writes to every block where the file system has no `fallocate`.
#[cfg(target_os = "linux")]
fn allocate(file: &std::fs::File, len: u64) -> io::Result<()> {
    let len = libc::off_t::try_from(len).map_err(|_| io::ErrorKind::Unsupported)?;
    loop {
        // SAFETY: the descriptor is open for as long as `file` is borrowed.
        // `fallocate` takes only integers and changes no memory of this
        // process.
        let r = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len) };
        if r == 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        // A signal: the same call again finishes the range.
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn allocate(_file: &std::fs::File, _len: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// The process's `RLIMIT_NOFILE` limits. `None` is unlimited
/// (`RLIM_INFINITY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NofileLimits {
    /// The soft limit: what the kernel enforces now.
    pub soft: Option<u64>,
    /// The hard limit: the most the soft limit may be raised to.
    pub hard: Option<u64>,
}

/// A limit as [`NofileLimits`] holds it. (`rlim_t` is `u64` on the
/// targets Gluon builds for; the conversion keeps any other width right.)
#[cfg(unix)]
#[allow(clippy::useless_conversion)]
fn limit_of(v: libc::rlim_t) -> Option<u64> {
    if v == libc::RLIM_INFINITY {
        None
    } else {
        Some(u64::from(v))
    }
}

/// `getrlimit(RLIMIT_NOFILE)`.
#[cfg(unix)]
fn get_nofile() -> io::Result<libc::rlimit> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `rl` is a live, writable `rlimit` for the call to fill; the
    // kernel does not keep the pointer.
    let r = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut rl) };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(rl)
}

/// Reads the process's `RLIMIT_NOFILE` soft and hard limits. Changes nothing:
/// the engine derives `max_open_files` from the soft limit with it.
/// Unsupported off Unix.
pub fn nofile_limits() -> io::Result<NofileLimits> {
    #[cfg(unix)]
    {
        let rl = get_nofile()?;
        Ok(NofileLimits {
            soft: limit_of(rl.rlim_cur),
            hard: limit_of(rl.rlim_max),
        })
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }
}

/// `kern.maxfilesperproc`: the most descriptors macOS lets one process
/// have open, which caps the soft limit whatever the hard limit says.
#[cfg(target_os = "macos")]
fn max_files_per_proc() -> io::Result<u64> {
    let mut v: libc::c_int = 0;
    let mut len: libc::size_t = size_of::<libc::c_int>();
    // SAFETY: the name is a NUL-terminated C string; `v` is a live,
    // writable `int` and `len` holds its size, which `sysctlbyname` never
    // writes past; no new value is passed (null, 0). The kernel keeps no
    // pointer after the call.
    let r = unsafe {
        libc::sysctlbyname(
            c"kern.maxfilesperproc".as_ptr(),
            (&raw mut v).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    u64::try_from(v).map_err(|_| io::Error::other("kern.maxfilesperproc is negative"))
}

/// Raises the process's `RLIMIT_NOFILE` soft limit to its hard limit, capped
/// on macOS by `kern.maxfilesperproc`, and returns the soft limit in force
/// after the call (`u64::MAX` if it is unlimited). Opt-in: the engine never
/// calls it; applications and `gluon-bench` do.
///
/// It never lowers the soft limit and never changes the hard limit; a
/// second call changes nothing. Unsupported off Unix.
#[allow(clippy::useless_conversion)]
pub fn raise_nofile_limit() -> io::Result<u64> {
    #[cfg(unix)]
    {
        let mut rl = get_nofile()?;
        // The target, compared as `u64` (`None`, unlimited, is the most).
        let as_u64 = |v: libc::rlim_t| limit_of(v).unwrap_or(u64::MAX);
        #[allow(unused_mut)]
        let mut target = rl.rlim_max;
        #[cfg(target_os = "macos")]
        {
            let cap = max_files_per_proc()?;
            if as_u64(target) > cap {
                target = libc::rlim_t::try_from(cap).unwrap_or(libc::RLIM_INFINITY);
            }
        }
        if as_u64(target) > as_u64(rl.rlim_cur) {
            rl.rlim_cur = target;
            // SAFETY: `rl` is a live `rlimit` the kernel only reads.
            let r = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raw const rl) };
            if r != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(as_u64(get_nofile()?.rlim_cur))
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }
}

/// The alignment that direct (uncached) I/O needs on one file system. Both
/// values are powers of two; [`io_alignment`] returns values in 512 B..=64
/// KiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Alignment {
    /// File offsets and lengths of uncached reads are multiples of this.
    pub offset: usize,
    /// Uncached reads land in buffers whose address is a multiple of this.
    pub memory: usize,
}

/// The smallest alignment [`io_alignment`] reports.
const MIN_ALIGN: u64 = 512;
/// The largest alignment [`io_alignment`] reports.
const MAX_ALIGN: u64 = 65536;
/// What [`io_alignment`] falls back to when a probe fails.
const FALLBACK_ALIGN: usize = 4096;

/// `v` if it is a power of two, raised to [`MIN_ALIGN`] and capped at
/// [`MAX_ALIGN`]; `None` otherwise (0 included). Raising is always safe:
/// a multiple of a power of two is aligned to it. Capping is not, for a
/// device that really needs more than 64 KiB; no known device does.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn clamp_align(v: u64) -> Option<usize> {
    if !v.is_power_of_two() {
        return None;
    }
    usize::try_from(v.clamp(MIN_ALIGN, MAX_ALIGN)).ok()
}

/// macOS: whether uncached reads may land in buffers aligned only to the
/// file system block (`f_bsize`, 4 KiB on APFS) rather than to the VM
/// page (16 KiB on Apple silicon). Settled by measuring device bytes per
/// uncached read on a RAM disk.
#[cfg(target_os = "macos")]
const MACOS_MEMORY_FROM_FS_BLOCK: bool = true;

/// The alignment direct I/O needs on the file system of `fd`, a file or a
/// directory:
///
/// - Linux: `statx` `STATX_DIOALIGN` (`dio_offset_align`,
///   `dio_mem_align`); if unavailable, the device's logical block size
///   (`BLKSSZGET` on a block device, else
///   `/sys/dev/block/MAJ:MIN/queue/logical_block_size` of the file's
///   device or, for a partition, its parent disk); else 4,096.
/// - macOS: `fstatfs` `f_bsize` for the offset. The memory alignment is
///   the smaller of `f_bsize` and `sysconf(_SC_PAGESIZE)`: measured, a
///   buffer aligned to 4 KiB moves no more device bytes than one aligned
///   to the 16 KiB page (`MACOS_MEMORY_FROM_FS_BLOCK`).
///
/// Never fails: a probe that fails falls back. Both fields are powers of
/// two in 512..=65,536; a smaller answer is raised to 512.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn io_alignment(fd: BorrowedFd<'_>) -> Alignment {
    let a = probe_alignment(fd);
    Alignment {
        offset: a.0.and_then(clamp_align).unwrap_or(FALLBACK_ALIGN),
        memory: a.1.and_then(clamp_align).unwrap_or(FALLBACK_ALIGN),
    }
}

/// macOS: `(f_bsize, memory)`, each `None` if its probe failed.
#[cfg(target_os = "macos")]
fn probe_alignment(fd: BorrowedFd<'_>) -> (Option<u64>, Option<u64>) {
    let mut st = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `fd` is a descriptor borrowed open for this call, and `st`
    // is writable memory of exactly `size_of::<statfs>()` bytes, which is
    // what `fstatfs` fills on success. The kernel keeps no pointer.
    let r = unsafe { libc::fstatfs(fd.as_raw_fd(), st.as_mut_ptr()) };
    let bsize = if r == 0 {
        // SAFETY: `fstatfs` returned 0, so it filled every field of `st`.
        let st = unsafe { st.assume_init() };
        Some(u64::from(st.f_bsize))
    } else {
        None
    };
    // SAFETY: `sysconf` takes an integer name and touches no memory of
    // this process; it returns -1 for an unknown name.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = u64::try_from(page).ok().filter(|&p| p > 0);
    let memory = match (MACOS_MEMORY_FROM_FS_BLOCK, bsize, page) {
        (true, Some(b), Some(p)) if b.is_power_of_two() => Some(b.min(p)),
        (_, _, Some(p)) => Some(p),
        (_, b, None) => b,
    };
    (bsize, memory)
}

/// Linux: `(offset, memory)`, each `None` if every probe failed.
#[cfg(target_os = "linux")]
fn probe_alignment(fd: BorrowedFd<'_>) -> (Option<u64>, Option<u64>) {
    let mut stx = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: `fd` is a descriptor borrowed open for this call; the path
    // is the empty C string, which `AT_EMPTY_PATH` makes name `fd` itself;
    // `stx` is writable memory of exactly `size_of::<statx>()` bytes, all
    // zero, which the kernel fills (in part) on success. It keeps no
    // pointer. A kernel without `statx` fails with `ENOSYS`.
    let r = unsafe {
        libc::statx(
            fd.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            stx.as_mut_ptr(),
        )
    };
    if r == 0 {
        // SAFETY: `statx` is plain integers, so the all-zero bytes were
        // already a valid value; the kernel only wrote integers over them.
        let stx = unsafe { stx.assume_init() };
        // Zero means the file does not support direct I/O.
        if stx.stx_mask & libc::STATX_DIOALIGN != 0
            && stx.stx_dio_offset_align != 0
            && stx.stx_dio_mem_align != 0
        {
            return (
                Some(u64::from(stx.stx_dio_offset_align)),
                Some(u64::from(stx.stx_dio_mem_align)),
            );
        }
    }
    let lbs = logical_block_size(fd);
    (lbs, lbs)
}

/// Linux: the logical block size of the device under `fd`: `BLKSSZGET`
/// if `fd` is a block device, else the file's device in sysfs (the
/// partition's parent disk if the device is a partition).
#[cfg(target_os = "linux")]
fn logical_block_size(fd: BorrowedFd<'_>) -> Option<u64> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let dup = fd.try_clone_to_owned().ok()?;
    let meta = std::fs::File::from(dup).metadata().ok()?;
    if meta.file_type().is_block_device() {
        let mut size: libc::c_int = 0;
        // SAFETY: `fd` is a descriptor borrowed open for this call, and a
        // block device. `BLKSSZGET` writes one `int` through its argument,
        // which points at `size`, live for the call. The kernel keeps no
        // pointer.
        let r = unsafe { libc::ioctl(fd.as_raw_fd(), libc::BLKSSZGET, &raw mut size) };
        if r == 0 {
            return u64::try_from(size).ok();
        }
        return None;
    }
    let dev = meta.dev();
    let (major, minor) = (libc::major(dev), libc::minor(dev));
    let base = format!("/sys/dev/block/{major}:{minor}");
    [
        format!("{base}/queue/logical_block_size"),
        format!("{base}/../queue/logical_block_size"),
    ]
    .iter()
    .find_map(|p| std::fs::read_to_string(p).ok()?.trim().parse().ok())
}

/// A heap buffer whose address is a multiple of its alignment. Derefs to
/// `[u8]` of exactly the length asked for. `Send` and `Sync`, so a cached
/// block can hold one.
///
/// Every byte is initialised whichever constructor made it: zeroed at
/// allocation ([`AlignedBuf::zeroed`]), copied in
/// ([`AlignedBuf::copy_from`]), or filled and zero-padded by
/// [`ReadBuf::finish`].
pub struct AlignedBuf {
    /// The allocation, or for `len = 0` a dangling pointer equal to
    /// `align` (non-null and aligned, never dereferenced or freed).
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: an `AlignedBuf` owns its allocation outright, like a `Box<[u8]>`:
// no other value points into it, and `&AlignedBuf` gives only shared
// access to the bytes. Moving it to another thread or sharing it is as
// safe as for `Box<[u8]>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: as above; shared references allow reads only.
unsafe impl Sync for AlignedBuf {}

impl std::fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("align", &self.align)
            .finish()
    }
}

/// How [`alloc_aligned`] obtains memory.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fill {
    /// `alloc_zeroed`: every byte 0.
    Zero,
    /// `alloc`: the bytes are uninitialised, and the caller must write each
    /// one before safe code can read it.
    Uninit,
}

/// `len` bytes at an address that is a multiple of `align`: the shared
/// checks and allocation of every [`AlignedBuf`] constructor. Returns the
/// pointer, which for `len = 0` is the dangling `align` (nothing is
/// allocated) and otherwise a live allocation of
/// `Layout::from_size_align(len, align)`, freed by whoever ends up owning
/// it ([`AlignedBuf`] or [`ReadBuf`], whose `Drop`s rebuild that layout).
///
/// `align` not a power of two, or `len` rounded up to `align` not fitting
/// an `isize`, is `InvalidInput`; an allocation failure is `OutOfMemory`.
fn alloc_aligned(len: usize, align: usize, fill: Fill) -> io::Result<NonNull<u8>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("aligned buffer of {len} B at alignment {align}"),
        )
    };
    if !align.is_power_of_two() {
        return Err(invalid());
    }
    // Checks that `len` rounded up to `align` fits in an `isize`.
    let layout = Layout::from_size_align(len, align).map_err(|_| invalid())?;
    if len == 0 {
        return NonNull::new(std::ptr::without_provenance_mut(align)).ok_or_else(invalid);
    }
    let p = match fill {
        // SAFETY: `layout` has a non-zero size (`len > 0`) and a valid
        // power-of-two alignment (checked by `Layout::from_size_align`).
        Fill::Zero => unsafe { std::alloc::alloc_zeroed(layout) },
        // SAFETY: as above. The bytes are uninitialised; the caller writes
        // them before exposing them (see `Fill::Uninit`).
        Fill::Uninit => unsafe { std::alloc::alloc(layout) },
    };
    NonNull::new(p).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("aligned buffer of {len} B at alignment {align}"),
        )
    })
}

/// Frees what [`alloc_aligned`] returned for `(len, align)`; nothing for
/// `len = 0`.
///
/// # Safety
///
/// `ptr` must come from `alloc_aligned(len, align, _)`, which succeeded,
/// and must not be used, or freed again, afterwards.
unsafe fn free_aligned(ptr: NonNull<u8>, len: usize, align: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: by the contract, `ptr` was allocated with exactly this
    // layout (`alloc_aligned` checked it with `from_size_align`), and this
    // is its only free.
    unsafe {
        std::alloc::dealloc(ptr.as_ptr(), Layout::from_size_align_unchecked(len, align));
    }
}

impl AlignedBuf {
    /// `len` zero bytes at an address that is a multiple of `align`.
    /// `align` must be a power of two, and `len` rounded up to `align`
    /// must fit in an `isize`; otherwise this is an `InvalidInput` error,
    /// not a panic. `len = 0` is allowed. An allocation failure is an
    /// `OutOfMemory` error.
    pub fn zeroed(len: usize, align: usize) -> io::Result<AlignedBuf> {
        let ptr = alloc_aligned(len, align, Fill::Zero)?;
        Ok(AlignedBuf { ptr, len, align })
    }

    /// The alignment the buffer was allocated with.
    pub fn align(&self) -> usize {
        self.align
    }

    /// A copy of `src` at an address that is a multiple of `align`, of
    /// exactly `src.len()` bytes. The bytes are copied into fresh memory,
    /// never zeroed first. Errors as [`AlignedBuf::zeroed`]: `InvalidInput`
    /// for an `align` that is not a power of two or a length that, rounded up
    /// to `align`, does not fit an `isize`; `OutOfMemory` if the allocation
    /// fails. `src` empty is allowed.
    pub fn copy_from(src: &[u8], align: usize) -> io::Result<AlignedBuf> {
        let len = src.len();
        let ptr = alloc_aligned(len, align, Fill::Uninit)?;
        if len > 0 {
            // SAFETY: `src` is `len` readable bytes; `ptr` is a fresh
            // allocation of `len` writable bytes, so the two cannot
            // overlap. After the copy every byte of the allocation is
            // initialised, which `AlignedBuf`'s `Deref` relies on.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), len) };
        }
        Ok(AlignedBuf { ptr, len, align })
    }

    /// `len` bytes at an address that is a multiple of `align`, for reads
    /// to fill, never zeroed first. See [`ReadBuf`] for the fill-or-error
    /// contract. Errors as [`AlignedBuf::zeroed`].
    pub fn for_read(len: usize, align: usize) -> io::Result<ReadBuf> {
        let ptr = alloc_aligned(len, align, Fill::Uninit)?;
        Ok(ReadBuf {
            ptr,
            len,
            align,
            filled: 0,
        })
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `alloc_aligned(self.len, self.align, _)`
        // (in `zeroed`, `copy_from`, or the `for_read` that a
        // `ReadBuf::finish` handed over), neither field ever changes, and
        // this is the only place it is freed.
        unsafe { free_aligned(self.ptr, self.len, self.align) }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: for `len > 0`, `ptr` is a live allocation of `len` bytes,
        // all initialised (see the type's docs: zeroed, copied in, or
        // filled and zero-padded by `ReadBuf::finish`; later written only
        // through `deref_mut`), owned by `self` and borrowed here for
        // `&self`'s lifetime. For `len = 0`, `ptr` is non-null and aligned,
        // which is all an empty slice needs.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `deref`; `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// An aligned buffer that reads fill from the front, made by
/// [`AlignedBuf::for_read`]. Its first [`ReadBuf::filled`] bytes are
/// initialised and readable; the rest are not, and safe code can never observe
/// them: a `ReadBuf` does not deref to `[u8]`, and [`ReadBuf::finish`] either
/// errors (the buffer is freed) or writes zeros over the unfilled tail before
/// handing out the [`AlignedBuf`]. A `ReadBuf` dropped unfinished, after a
/// failed read for one, frees its memory and exposes nothing.
///
/// The bytes past `filled` are only ever written through raw pointers
/// (a copy, the kernel's `pread`, or `write_bytes`), never through a
/// reference, so no `&[u8]` or `&mut [u8]` ever covers an uninitialised
/// byte.
pub struct ReadBuf {
    /// As [`AlignedBuf::ptr`]: from `alloc_aligned(len, align, Uninit)`.
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
    /// `[0, filled)` is initialised; `filled <= len`.
    filled: usize,
}

// SAFETY: a `ReadBuf` owns its allocation outright, like an `AlignedBuf`;
// moving it to another thread moves that ownership.
unsafe impl Send for ReadBuf {}
// SAFETY: `&ReadBuf` reads only the initialised prefix (`filled_bytes`)
// and plain fields; every write needs `&mut self` or `self`.
unsafe impl Sync for ReadBuf {}

impl std::fmt::Debug for ReadBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadBuf")
            .field("len", &self.len)
            .field("align", &self.align)
            .field("filled", &self.filled)
            .finish()
    }
}

impl ReadBuf {
    /// The buffer's length: what [`ReadBuf::finish`] returns.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer's length is 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The alignment the buffer was allocated with.
    pub fn align(&self) -> usize {
        self.align
    }

    /// The address of the buffer's first byte (a multiple of `align` when
    /// `len > 0`). Never dereferenced by safe code.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// How many bytes from the front are filled.
    pub fn filled(&self) -> usize {
        self.filled
    }

    /// The filled bytes, `[0, filled)`.
    pub fn filled_bytes(&self) -> &[u8] {
        // SAFETY: `[0, filled)` lies inside the allocation (`filled <=
        // len`) and every byte of it was written (the type's invariant).
        // For `filled = 0` the pointer is non-null and aligned, which is
        // all an empty slice needs. Borrowed for `&self`'s lifetime; every
        // write needs `&mut self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.filled) }
    }

    /// The first unfilled byte and how many follow it, `[filled, len)`.
    fn spare(&mut self) -> (*mut u8, usize) {
        // `filled <= len`, so the result is inside the allocation or one
        // past its end (for `len = 0`, the dangling pointer itself), with
        // the allocation's provenance. Callers write through it only when
        // the second value is non-zero.
        let p = self.ptr.as_ptr().wrapping_add(self.filled);
        (p, self.len - self.filled)
    }

    /// Copies `src` to `[filled, filled + src.len())` and advances
    /// `filled`. If `src` does not fit in what is left, this is an
    /// `InvalidInput` error and nothing is written.
    pub fn fill_from(&mut self, src: &[u8]) -> io::Result<()> {
        let (dst, room) = self.spare();
        if src.len() > room {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "fill of {} B into {room} B left of a {} B read buffer",
                    src.len(),
                    self.len
                ),
            ));
        }
        if !src.is_empty() {
            // SAFETY: `dst` is the start of `room >= src.len()` writable
            // bytes of this buffer's allocation, which `src` (a shared
            // borrow alive while `&mut self` is) cannot overlap. Raw
            // pointers only: no reference covers the uninitialised bytes.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        }
        self.filled += src.len();
        Ok(())
    }

    /// One `pread(2)` of up to `len - filled` bytes at `offset` of `fd`
    /// into `[filled, len)`, as [`pread`] (and recorded like it by
    /// [`record_preads`], with `len - filled` as the length asked for and
    /// the address of byte `filled`). Advances `filled` by the count read
    /// and returns it, short or 0 as for [`pread`], also just below 2 GiB. An
    /// error leaves `filled` unchanged.
    #[cfg(unix)]
    pub fn pread(&mut self, fd: BorrowedFd<'_>, offset: u64) -> io::Result<usize> {
        let (dst, room) = self.spare();
        // SAFETY: `dst` is the start of `room` writable bytes of this
        // buffer's allocation, borrowed uniquely through `&mut self` for
        // the call.
        let n = unsafe { pread_raw(fd, dst, room, offset) }?;
        // `pread` never returns more than it was asked for; a kernel that
        // did would be a broken one, and is an error, not a bad `filled`.
        if n > room {
            return Err(io::Error::other(format!(
                "pread returned {n} B for {room} B asked"
            )));
        }
        self.filled += n;
        Ok(n)
    }

    /// Ends the fill. Fewer than `min` bytes filled (a `min` above `len`
    /// included) is an `UnexpectedEof` error, and the buffer is freed.
    /// Otherwise the bytes `[filled, len)` are set to 0 and the whole
    /// `len`-byte buffer is returned; `finish(len)` is the strict
    /// fill-or-error form.
    pub fn finish(mut self, min: usize) -> io::Result<AlignedBuf> {
        if self.filled < min {
            // `self` drops here and frees the allocation.
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "read buffer filled {} B of the {min} B needed ({} B long)",
                    self.filled, self.len
                ),
            ));
        }
        let (dst, room) = self.spare();
        if room > 0 {
            // SAFETY: `dst` is the start of the `room` unfilled bytes of
            // this buffer's allocation, owned by `self`. After this every
            // byte of `[0, len)` is initialised, which `AlignedBuf`'s
            // `Deref` relies on.
            unsafe { std::ptr::write_bytes(dst, 0, room) };
        }
        // The allocation moves to the `AlignedBuf` with the same `len` and
        // `align`, so its `Drop` frees it with the layout it was made
        // with; `ManuallyDrop` keeps `ReadBuf`'s `Drop` from freeing it
        // too.
        let me = std::mem::ManuallyDrop::new(self);
        Ok(AlignedBuf {
            ptr: me.ptr,
            len: me.len,
            align: me.align,
        })
    }
}

impl Drop for ReadBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `alloc_aligned(self.len, self.align,
        // Uninit)` in `for_read`; the fields never change, and `finish`
        // hands the allocation over without running this. Freeing reads no
        // byte, so the uninitialised tail is never observed.
        unsafe { free_aligned(self.ptr, self.len, self.align) }
    }
}

/// Alignment of a [`SharedBuf`]'s count.
const COUNT_ALIGN: usize = std::mem::align_of::<AtomicUsize>();
/// Size of a [`SharedBuf`]'s count.
const COUNT_SIZE: usize = std::mem::size_of::<AtomicUsize>();

/// Where a [`SharedBuf`] of `len` bytes keeps its count: `len` rounded up
/// to the count's alignment. `None` on overflow.
fn count_offset(len: usize) -> Option<usize> {
    len.checked_next_multiple_of(COUNT_ALIGN)
}

/// Immutable bytes shared by a reference count that lives in the same
/// allocation: what the block cache holds for a data block.
///
/// The count sits right after the bytes, at the first offset at or past
/// `len` that is aligned for an `AtomicUsize`, so one allocation holds
/// both, and no reference to the bytes ever covers the count. Clones share
/// the allocation, as with `Arc<[u8]>`; the last one dropped frees it. The
/// bytes never change once made.
///
/// Two ways to make one:
///
/// - [`SharedBuf::adopt`] takes over an [`AlignedBuf`] that has room for
///   the count past the bytes it is to expose. A table block read into a
///   buffer of exactly its framed length has its 16-byte trailer there,
///   no longer needed once checked, so the read buffer becomes the shared
///   one with no copy and no allocation.
/// - [`SharedBuf::copy_from`] copies bytes into a fresh allocation of
///   `len` rounded up to the count's alignment, plus the count.
///
/// The handle is two words: the pointer, the length (a `u32`), and the
/// two bytes that rebuild the allocation's layout to free it.
pub struct SharedBuf {
    /// The allocation's first byte; the bytes start there.
    ptr: NonNull<u8>,
    /// The bytes exposed.
    len: u32,
    /// The allocation's size minus `len`: at least the count's offset
    /// past `len` plus its size.
    tail: u8,
    /// `log2` of the allocation's alignment.
    align_log2: u8,
}

// SAFETY: a `SharedBuf` is an `Arc<[u8]>` in all but layout: the bytes are
// never written after construction, so shared access from any thread is
// safe, and the count is only touched atomically, with the
// `Release`/`Acquire` pair before the free that `Arc` uses.
unsafe impl Send for SharedBuf {}
// SAFETY: as above; `&SharedBuf` allows reads of the bytes and atomic
// operations on the count only.
unsafe impl Sync for SharedBuf {}

impl std::fmt::Debug for SharedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBuf")
            .field("len", &self.len)
            .field("alloc_len", &self.alloc_len())
            .finish()
    }
}

impl SharedBuf {
    /// Takes over `buf`'s allocation and exposes its first `len` bytes,
    /// with no copy and no allocation. The count goes in the bytes past
    /// `len`, which must have room for it, aligned: `len` rounded up to the
    /// count's alignment (8 on 64-bit targets), plus its size, at most
    /// `buf.len()`. `buf` is handed back unchanged if there is no room,
    /// its address is not aligned for the count, `len` does not fit a
    /// `u32`, or `buf.len() - len` exceeds 255.
    ///
    /// The bytes past `len` are overwritten by the count and never exposed.
    pub fn adopt(buf: AlignedBuf, len: usize) -> Result<SharedBuf, AlignedBuf> {
        let Some(off) = count_offset(len) else {
            return Err(buf);
        };
        let fits = off.checked_add(COUNT_SIZE).is_some_and(|e| e <= buf.len);
        let aligned = buf.ptr.as_ptr().addr().is_multiple_of(COUNT_ALIGN);
        let (Ok(len32), Ok(tail)) = (u32::try_from(len), u8::try_from(buf.len - len.min(buf.len)))
        else {
            return Err(buf);
        };
        if !fits || !aligned {
            return Err(buf);
        }
        // `buf.len >= COUNT_SIZE > 0`, so `buf` owns a live allocation of
        // `buf.len` bytes at `buf.align`; it moves to the `SharedBuf`, whose
        // `Drop` frees it with that layout. `ManuallyDrop` keeps
        // `AlignedBuf`'s `Drop` from freeing it too.
        let buf = std::mem::ManuallyDrop::new(buf);
        // SAFETY: `[off, off + COUNT_SIZE)` lies inside the allocation
        // (`fits`) and is aligned for an `AtomicUsize` (the address and
        // `off` are both multiples of `COUNT_ALIGN`). No reference covers
        // it: `buf` was the allocation's only owner and is consumed, and
        // the bytes the new value exposes end at `len <= off`. A raw write.
        unsafe {
            buf.ptr
                .as_ptr()
                .add(off)
                .cast::<AtomicUsize>()
                .write(AtomicUsize::new(1));
        }
        Ok(SharedBuf {
            ptr: buf.ptr,
            len: len32,
            tail,
            align_log2: buf.align.trailing_zeros() as u8,
        })
    }

    /// A copy of `src`, in a fresh allocation at a multiple of `align`
    /// (raised to the count's alignment) of `src.len()` rounded up to the
    /// count's alignment plus the count's size. The bytes are copied, never
    /// zeroed first. Errors as [`AlignedBuf::zeroed`] (`InvalidInput` for
    /// an `align` that is not a power of two or a size that does not fit),
    /// and `InvalidInput` for a `src` longer than `u32::MAX` bytes.
    pub fn copy_from(src: &[u8], align: usize) -> io::Result<SharedBuf> {
        let len = src.len();
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("shared buffer of {len} B at alignment {align}"),
            )
        };
        if !align.is_power_of_two() {
            return Err(invalid());
        }
        let len32 = u32::try_from(len).map_err(|_| invalid())?;
        let off = count_offset(len).ok_or_else(invalid)?;
        let end = off.checked_add(COUNT_SIZE).ok_or_else(invalid)?;
        // At most `COUNT_ALIGN - 1 + COUNT_SIZE` bytes.
        let tail = u8::try_from(end - len).map_err(|_| invalid())?;
        let align = align.max(COUNT_ALIGN);
        // `end > 0`: a live allocation of `end` bytes at `align`, or an
        // error.
        let ptr = alloc_aligned(end, align, Fill::Uninit)?;
        // SAFETY: `ptr` is a fresh allocation of `end >= len` writable
        // bytes, which `src` cannot overlap; after the copy, `[0, len)` is
        // initialised, which `Deref` relies on. `[off, off + COUNT_SIZE)`
        // lies inside it and is aligned for an `AtomicUsize` (`ptr` is a
        // multiple of `align >= COUNT_ALIGN`, `off` of `COUNT_ALIGN`); the
        // count is written through a raw pointer. The bytes between `len`
        // and `off` stay uninitialised and are never read.
        unsafe {
            if len > 0 {
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), len);
            }
            ptr.as_ptr()
                .add(off)
                .cast::<AtomicUsize>()
                .write(AtomicUsize::new(1));
        }
        Ok(SharedBuf {
            ptr,
            len: len32,
            tail,
            align_log2: align.trailing_zeros() as u8,
        })
    }

    /// The number of bytes exposed.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether no bytes are exposed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The size of the whole allocation, the count included: the memory
    /// every clone of this value shares.
    pub fn alloc_len(&self) -> usize {
        self.len as usize + usize::from(self.tail)
    }

    /// The allocation's alignment.
    pub fn align(&self) -> usize {
        1 << self.align_log2
    }

    /// The address of the first byte.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// How many values share the allocation, for tests. Another thread may
    /// change it at any time.
    pub fn ref_count(this: &SharedBuf) -> usize {
        this.count().load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether `a` and `b` share one allocation.
    pub fn ptr_eq(a: &SharedBuf, b: &SharedBuf) -> bool {
        a.ptr == b.ptr
    }

    fn count(&self) -> &AtomicUsize {
        // `len` rounded up: at most `alloc_len() - COUNT_SIZE`, as both
        // constructors checked, so it neither overflows nor leaves the
        // allocation.
        let off = (self.len as usize).next_multiple_of(COUNT_ALIGN);
        // SAFETY: `[off, off + COUNT_SIZE)` lies inside the allocation,
        // which lives while `self` does, is aligned for an `AtomicUsize`,
        // and was initialised with one by the constructor. It is only ever
        // accessed atomically, through references like this one; no `&[u8]`
        // covers it (`Deref` stops at `len <= off`).
        unsafe { &*self.ptr.as_ptr().add(off).cast::<AtomicUsize>() }
    }
}

impl Clone for SharedBuf {
    fn clone(&self) -> SharedBuf {
        // Relaxed, as `Arc::clone`: a new reference is made from an
        // existing one, which keeps the allocation alive meanwhile.
        let old = self
            .count()
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if old > isize::MAX as usize {
            // As `Arc`: a count this high means leaked clones; wrapping
            // would free the allocation while it is still in use.
            std::process::abort();
        }
        SharedBuf {
            ptr: self.ptr,
            len: self.len,
            tail: self.tail,
            align_log2: self.align_log2,
        }
    }
}

impl Drop for SharedBuf {
    fn drop(&mut self) {
        use std::sync::atomic::{Ordering, fence};
        if self.count().fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        // As `Arc`'s drop: every other clone's use of the bytes happens
        // before the free.
        fence(Ordering::Acquire);
        // SAFETY: this was the last reference, so nothing uses the
        // allocation any more. `ptr` came from `alloc_aligned(alloc_len(),
        // align(), _)`, directly (`copy_from`) or through the `AlignedBuf`
        // that `adopt` took over (whose `len` is `alloc_len()` and whose
        // `align` is `align()`), and this is its only free.
        unsafe { free_aligned(self.ptr, self.alloc_len(), self.align()) }
    }
}

impl Deref for SharedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `[0, len)` lies inside the allocation (`len <
        // alloc_len()`), which lives while `self` does. Every byte of it is
        // initialised (an `AlignedBuf`'s bytes all are; `copy_from` copied
        // them) and is never written again: the count lies at or past
        // `len`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len as usize) }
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

thread_local! {
    /// The calls [`pread`] made on this thread while [`record_preads`]
    /// runs; `None` when nothing records.
    static RECORDING: RefCell<Option<Vec<Pread>>> = const { RefCell::new(None) };
}

/// One `pread(2)` of up to `buf.len()` bytes at `offset` of `fd`; returns
/// the count read, which for a regular file is short only at the end of the
/// file (0 at or past it). The exception is a read of about 2 GiB or more:
/// Linux moves at most 0x7ffff000 bytes in one call (a page short of 2 GiB),
/// so any longer read is short; macOS fails with `EINVAL` from 2 GiB on. An
/// offset that does not fit `off_t` is an error. `EINTR` is retried inside
/// the call; it is still one call.
///
/// While [`record_preads`] runs on this thread, the call is recorded.
#[cfg(unix)]
pub fn pread(fd: BorrowedFd<'_>, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    // SAFETY: `buf` is a live, writable slice of `buf.len()` bytes, borrowed
    // uniquely for the call.
    unsafe { pread_raw(fd, buf.as_mut_ptr(), buf.len(), offset) }
}

/// Fills `head` and then `out` with the bytes from `offset` of `fd` on, in
/// one `preadv(2)`: `out` is replaced by exactly `len` bytes. They land where
/// they stay, in memory that is not zeroed first.
///
/// `align` is what the descriptor's reads need (1 and 1 for none): `offset`,
/// `head.len()` and `len` must be multiples of `align.offset` and `head` must
/// start at a multiple of `align.memory`, or this is an `InvalidInput` error.
/// A `Vec`'s own address need not be aligned. If it is not (allocators
/// usually align large blocks to a page, but none promises to), `out` gets
/// room for `align.memory` more bytes, and the bytes are read at the first
/// aligned address and moved to the front.
///
/// A range past the end of the file is `UnexpectedEof`. On any error `out` is
/// empty. While [`record_preads`] runs on this thread, the call is recorded as
/// one read, at the address of its first buffer.
#[cfg(unix)]
pub fn pread_split(
    fd: BorrowedFd<'_>,
    offset: u64,
    head: &mut [u8],
    out: &mut Vec<u8>,
    len: usize,
    align: Alignment,
) -> io::Result<()> {
    out.clear();
    let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, what.to_owned());
    let Alignment {
        offset: a,
        memory: m,
    } = align;
    if !a.is_power_of_two() || !m.is_power_of_two() {
        return Err(invalid("an alignment that is not a power of two"));
    }
    let total = head
        .len()
        .checked_add(len)
        .filter(|&t| isize::try_from(t).is_ok())
        .ok_or_else(|| invalid("a read larger than memory"))?;
    if !offset.is_multiple_of(a as u64)
        || !head.len().is_multiple_of(a)
        || !len.is_multiple_of(a)
        || (!head.is_empty() && !head.as_ptr().addr().is_multiple_of(m))
    {
        return Err(invalid("a split read that is not aligned"));
    }
    let shift = aligned_room(out, len, m)?;
    let step = a.max(m);
    let mut got = 0;
    while got < total {
        // What is left of the two parts, from byte `got` on.
        let h = got.min(head.len());
        let d = got - h;
        let (hp, hn) = (head.as_mut_ptr().wrapping_add(h), head.len() - h);
        let (dp, dn) = (out.as_mut_ptr().wrapping_add(shift + d), len - d);
        // SAFETY: `hp` starts the last `hn` bytes of `head`, borrowed
        // uniquely. `dp` starts `dn` bytes that end at `shift + len` of
        // `out`'s allocation, which `aligned_room` made at least that long;
        // `out` is borrowed uniquely and has no element (its length is 0), so
        // no reference covers them. The two do not overlap.
        let n = unsafe { preadv_raw(fd, (hp, hn), (dp, dn), offset + got as u64) }?;
        // A count above what was asked for is a broken kernel's.
        if n > total - got {
            return Err(io::Error::other(format!(
                "preadv returned {n} B for {} B asked",
                total - got
            )));
        }
        got += n;
        // Short only at the end of the file; it is continued only from a
        // position that keeps the read aligned.
        if n == 0 || (got < total && !got.is_multiple_of(step)) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("read {got} B of {total} B at {offset}"),
            ));
        }
    }
    if shift > 0 {
        let p = out.as_mut_ptr();
        // SAFETY: both ranges lie in `out`'s allocation (`shift + len` is at
        // most its capacity) and may overlap, which `copy` allows. The source
        // was filled by the reads above.
        unsafe { std::ptr::copy(p.add(shift), p, len) };
    }
    // SAFETY: `len` is at most the capacity, and the first `len` bytes were
    // written: the loop ends only once every byte of both parts was read, and
    // a shifted read was moved to the front.
    unsafe { out.set_len(len) };
    Ok(())
}

/// Makes room in the empty `out` for `len` bytes at a multiple of `mem` (a
/// power of two), and returns how far into it they start: 0 unless the
/// allocation itself is not aligned.
#[cfg(unix)]
fn aligned_room(out: &mut Vec<u8>, len: usize, mem: usize) -> io::Result<usize> {
    // What is asked of the allocator: just the bytes, then room to shift them.
    for room in [Some(len), len.checked_add(mem - 1)] {
        let shift = out.as_ptr().addr().wrapping_neg() & (mem - 1);
        if shift.checked_add(len).is_some_and(|n| n <= out.capacity()) {
            return Ok(shift);
        }
        // The old buffer goes first: the two never live together.
        *out = Vec::new();
        room.ok_or(io::ErrorKind::InvalidInput)
            .and_then(|n| {
                out.try_reserve_exact(n)
                    .map_err(|_| io::ErrorKind::OutOfMemory)
            })
            .map_err(|k| io::Error::new(k, format!("a read buffer of {len} B")))?;
    }
    // `len + mem - 1` bytes hold `len` at a multiple of `mem` wherever
    // they start.
    Ok(out.as_ptr().addr().wrapping_neg() & (mem - 1))
}

/// One `preadv(2)` into two buffers, given as pointer and length, either of
/// which may be empty or uninitialised. `EINTR` is retried.
///
/// # Safety
///
/// Each pointer must be valid for writes of its length for the whole call, and
/// nothing else may access those bytes meanwhile.
#[cfg(unix)]
unsafe fn preadv_raw(
    fd: BorrowedFd<'_>,
    first: (*mut u8, usize),
    second: (*mut u8, usize),
    offset: u64,
) -> io::Result<usize> {
    let off = libc::off_t::try_from(offset).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("read offset {offset} does not fit off_t"),
        )
    })?;
    let iov = [first, second].map(|(p, n)| libc::iovec {
        iov_base: p.cast(),
        iov_len: n,
    });
    // An empty first buffer is left out.
    let iov = if first.1 == 0 { &iov[1..] } else { &iov[..] };
    let raw = fd.as_raw_fd();
    let _ = RECORDING.try_with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(Pread {
                fd: raw,
                offset,
                len: first.1 + second.1,
                addr: iov[0].iov_base as usize,
            });
        }
    });
    loop {
        // SAFETY: `fd` is a descriptor borrowed open for this call; `iov`
        // is one or two entries, each valid for writes of its length (the
        // caller's contract). The kernel keeps no pointer after the call.
        let r = unsafe { libc::preadv(raw, iov.as_ptr(), iov.len() as libc::c_int, off) };
        if let Ok(n) = usize::try_from(r) {
            return Ok(n);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// [`pread`] into `len` bytes at `ptr`, which may be uninitialised: the
/// kernel writes them and no reference to them is made here. Recorded as
/// [`pread`] is.
///
/// # Safety
///
/// `ptr` must be valid for writes of `len` bytes for the whole call, and
/// nothing else may access those bytes meanwhile.
#[cfg(unix)]
unsafe fn pread_raw(
    fd: BorrowedFd<'_>,
    ptr: *mut u8,
    len: usize,
    offset: u64,
) -> io::Result<usize> {
    let off = libc::off_t::try_from(offset).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("read offset {offset} does not fit off_t"),
        )
    })?;
    let raw = fd.as_raw_fd();
    let _ = RECORDING.try_with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(Pread {
                fd: raw,
                offset,
                len,
                addr: ptr as usize,
            });
        }
    });
    loop {
        // SAFETY: `fd` is a descriptor borrowed open for this call; `ptr`
        // is valid for writes of `len` bytes (the caller's contract), the
        // most `pread` writes. The kernel keeps no pointer after the call.
        let r = unsafe { libc::pread(raw, ptr.cast(), len, off) };
        if let Ok(n) = usize::try_from(r) {
            return Ok(n);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// Restores the recording that was active before [`record_preads`]
/// started, also if `f` panics.
struct Restore {
    prev: Option<Option<Vec<Pread>>>,
}

impl Restore {
    /// Ends this recording: returns its calls and restores the previous
    /// recording, which also gets them (an enclosing recording sees every
    /// call made while it ran).
    fn finish(mut self) -> Vec<Pread> {
        let prev = self.prev.take().unwrap_or(None);
        RECORDING.with(|r| {
            let mut r = r.borrow_mut();
            let mine = r.take().unwrap_or_default();
            *r = prev.map(|mut p| {
                p.extend_from_slice(&mine);
                p
            });
            mine
        })
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            let _ = RECORDING.try_with(|r| *r.borrow_mut() = prev);
        }
    }
}

/// Runs `f` and returns its result with every [`pread`] this thread made
/// while it ran, in order. Calls made by other threads are not recorded.
pub fn record_preads<T>(f: impl FnOnce() -> T) -> (T, Vec<Pread>) {
    let prev = RECORDING.with(|r| r.replace(Some(Vec::new())));
    let restore = Restore { prev: Some(prev) };
    let out = f();
    (out, restore.finish())
}

// ---------------------------------------------------------------------------
// The wired frame arena
//
// Design (lazy slabs):
//
// - The arena holds heap only for the slabs it has opened: one allocation
//   of the global allocator per slab, made by the first take that needs it
//   (so a counting allocator sees every slab as the heap it is, and the
//   arena holds the frames handed out plus at most one partly used slab).
//   A slab is 1 MiB of frames (256); the last one holds fewer if the
//   arena does.
// - A slab's allocation is its 1 MiB of frames, then its head: the
//   arena's address, the slab's first slot and the slab's side table (one
//   `AtomicU32` per frame), 1,088 bytes. So a slab is one allocation, its side
//   table charged with it. The allocation is aligned to `SLAB_ALIGN` (2 MiB,
//   more than its length), so a frame's slab starts at the frame's address
//   rounded down to it, and the head lies a fixed 1 MiB further: a dropped
//   frame finds its arena and slot with no lookup and no process-wide lock
//   (the registry of live regions is gone). A short last slab is allocated at
//   full length all the same; only its frames and head are ever written, so
//   the gap costs no resident memory.
// - The arena keeps a directory of its slabs (one pointer per slab of its
//   capacity, allocated at `new`: 8 bytes per MiB of capacity). A slab is
//   published once (under the `grow` mutex): zeroed, wired (`mlock`, when
//   wiring), its head written, its directory entry stored (`Release`),
//   then `ready`, the slots in the slabs opened so far, raised (`Release`).
//   Slabs are freed (after `munlock`) only when the arena itself goes.
// - Frames are handed out from a free list first, then from a bump index
//   (`fresh`) over the slots never handed out, which never passes `ready`:
//   the first take past it opens the next slab. An `mlock` failure frees
//   the slab it could not wire and marks the arena failed: no slab is
//   opened after it, and a take that needs a new slab returns `None`
//   (frames of the slabs already open are still handed out). A slab that
//   cannot be allocated (out of memory) also makes that take `None`.
// - The free list is a lock-free stack (Treiber) of slot indices (slot =
//   slab × 256 + frame), its head a 64-bit word holding the top slot (plus
//   one; 0 is empty) and a 32-bit tag bumped on every change, so a pop that
//   read a stale `next` fails its compare-exchange (no ABA). A slot's
//   `next` lies in its slab's side table: a frame's 4,096 bytes are all its
//   holder's.
// - A frame is a bare pointer (8 bytes, so the engine's page handle keeps
//   its size), derived from its slab's allocation. Dropping it reads its
//   slab's head, gives the slot back, then releases the strong count of the
//   arena it held: a frame keeps its arena, and so its slabs, alive, and
//   the slabs are unwired and freed only when the last frame and the
//   `WiredFrames` handle are gone.

/// Bytes of an arena frame.
const ARENA_FRAME: usize = 4096;
/// The alignment of a slab's frames, and the unit its length and wired
/// bytes are rounded to: a 16 KiB VM page (Apple silicon's; a multiple of
/// the 4 KiB page elsewhere).
const ARENA_VM_PAGE: usize = 16 << 10;
/// The most frame bytes a slab holds (and one `mlock` wires): 1 MiB.
const ARENA_SLAB: usize = 1 << 20;
/// Frames per slab.
const SLAB_FRAMES: usize = ARENA_SLAB / ARENA_FRAME;
/// Where a slab's [`SlabHead`] lies in its allocation: after its frames.
const SLAB_HEAD_AT: usize = ARENA_SLAB;
/// A slab's allocation: its frames and its head.
const SLAB_ALLOC: usize = SLAB_HEAD_AT + std::mem::size_of::<SlabHead>();
/// A slab allocation's alignment: a power of two no smaller than
/// [`SLAB_ALLOC`], so that a frame's address rounded down to it is its
/// slab's start.
const SLAB_ALIGN: usize = SLAB_ALLOC.next_power_of_two();
/// The low bit of a [`PageFrame`]'s pointer: set for an arena frame (frames
/// are 4 KiB-aligned, so the bit is free).
const ARENA_TAG: usize = 1;

/// Every slab's allocation (a short last slab's too).
const SLAB_LAYOUT: Layout = match Layout::from_size_align(SLAB_ALLOC, SLAB_ALIGN) {
    Ok(l) => l,
    Err(_) => panic!("a slab is a layout"),
};

const _: () = assert!(SLAB_HEAD_AT.is_multiple_of(std::mem::align_of::<SlabHead>()));
const _: () = assert!(SLAB_ALLOC <= SLAB_ALIGN && SLAB_ALIGN == 2 << 20);

/// The test hook [`WiredFrames::fail_mlock`].
static FAIL_MLOCK: AtomicBool = AtomicBool::new(false);

/// The head of a slab, after its frames in its allocation. Written once,
/// before the slab is published; only the side table changes after.
#[repr(C)]
struct SlabHead {
    /// The arena (`Arc::as_ptr` of its `Arc`).
    arena: *const ArenaInner,
    /// The slab's first slot: its number × [`SLAB_FRAMES`].
    first: usize,
    /// The side table: each free frame's successor on the free list (`slot +
    /// 1`, 0 none). On cache lines of its own, so a push does not share one
    /// with the fields every frame's drop reads.
    next: SideTable,
}

/// A slab's side table, cache-line aligned.
#[repr(C, align(64))]
struct SideTable([AtomicU32; SLAB_FRAMES]);

/// The shared state of a [`WiredFrames`] arena: owned by an `Arc` that the
/// handle and every frame handed out hold a strong count of.
struct ArenaInner {
    frames: usize,
    /// Asked to wire, on macOS.
    wire: bool,
    /// The free slots, linked through their slabs' side tables.
    free: FreeList,
    /// Each slab's allocation (its head), by slab number; null until the
    /// slab is opened. Stored once, under `grow`.
    slabs: Box<[AtomicPtr<u8>]>,
    /// The first slot never handed out.
    fresh: AtomicUsize,
    /// The slots of the slabs opened so far: `fresh` never passes it.
    ready: AtomicUsize,
    /// Held while a slab is opened.
    grow: Mutex<()>,
    /// An `mlock` of this arena failed.
    failed: AtomicBool,
    /// Slabs opened.
    opened: AtomicUsize,
    /// Bytes wired (whole slabs, the last rounded to a VM page).
    wired: AtomicUsize,
    /// Frames handed out and not given back.
    out: AtomicUsize,
    /// Canary `ArenaDoubleHandout`: a slot given back is pushed twice.
    #[cfg(gluon_canary)]
    double: AtomicBool,
}

// SAFETY: the slab pointers name allocations this value owns outright (it
// frees them when dropped); their frames' bytes are reached only through
// frames, each slot by one holder at a time (the free list hands a slot to
// one taker, and only its frame's drop gives it back), and their heads
// only through shared references to immutable fields and atomics. Every
// other field is an atomic or a mutex.
unsafe impl Send for ArenaInner {}
// SAFETY: as above; `&ArenaInner` touches only atomics and the mutex.
unsafe impl Sync for ArenaInner {}

/// The start of the slab the frame at `frame` lies in (with the frame's
/// provenance, which covers the slab's allocation), and its head.
///
/// # Safety
///
/// `frame` must be a frame pointer an arena handed out (derived from its
/// slab's allocation), whose holder keeps the arena, and so the slab,
/// alive for `'a`.
#[inline]
unsafe fn slab_of<'a>(frame: *mut u8) -> (*mut u8, &'a SlabHead) {
    let base = frame.map_addr(|a| a & !(SLAB_ALIGN - 1));
    // SAFETY: by the contract, `frame` lies in a live slab allocation,
    // aligned to `SLAB_ALIGN` and shorter than it, so rounding it down gives
    // the allocation's start; the head lies `SLAB_HEAD_AT` into it, written
    // before the frame was handed out, and its fields other than the
    // atomics never change after.
    let head = unsafe { &*base.wrapping_add(SLAB_HEAD_AT).cast::<SlabHead>() };
    (base, head)
}

impl ArenaInner {
    /// The frames of slab `k`.
    #[inline]
    fn slab_frames(&self, k: usize) -> usize {
        self.frames.saturating_sub(k * SLAB_FRAMES).min(SLAB_FRAMES)
    }

    /// The frame bytes of slab `k`, rounded up to a VM page: what is wired.
    #[inline]
    fn slab_bytes(&self, k: usize) -> usize {
        (self.slab_frames(k) * ARENA_FRAME).next_multiple_of(ARENA_VM_PAGE)
    }

    /// The start of an opened slab `k`, and its head.
    #[inline]
    fn slab(&self, k: usize) -> Option<(NonNull<u8>, &SlabHead)> {
        let base = NonNull::new(self.slabs.get(k)?.load(Ordering::Acquire))?;
        // SAFETY: a non-null directory entry is a slab's allocation of
        // `SLAB_ALLOC` bytes, its head written at `SLAB_HEAD_AT` before the
        // entry was stored (`Release`, read with `Acquire` above), freed
        // only when this arena drops, which `&self` rules out.
        let head = unsafe { &*base.as_ptr().add(SLAB_HEAD_AT).cast::<SlabHead>() };
        Some((base, head))
    }

    /// The side-table entry of `slot`.
    #[inline]
    fn link(&self, slot: usize) -> Option<&AtomicU32> {
        let (_, head) = self.slab(slot / SLAB_FRAMES)?;
        head.next.0.get(slot % SLAB_FRAMES)
    }

    /// Slot `slot`'s frame: in its slab's allocation, before the head.
    #[inline]
    fn frame(&self, slot: usize) -> Option<NonNull<u8>> {
        let (base, _) = self.slab(slot / SLAB_FRAMES)?;
        // SAFETY: `slot % SLAB_FRAMES < SLAB_FRAMES`, so the frame's 4,096
        // bytes lie in the slab's first 1 MiB, inside its allocation, which
        // `base` has provenance over; the result is not null.
        Some(unsafe { base.add((slot % SLAB_FRAMES) * ARENA_FRAME) })
    }

    /// A slot to hand out: a free one, else a fresh one (opening its slab
    /// first if needed); `None` when the arena is exhausted or the slab
    /// could not be opened. `me` is `Arc::as_ptr` of this arena.
    fn take_slot(&self, me: *const ArenaInner) -> Option<usize> {
        loop {
            if let Some(s) = self.free.pop(|s| self.link(s)) {
                return Some(s);
            }
            let f = self.fresh.load(Ordering::Acquire);
            if f >= self.frames {
                return None;
            }
            if f < self.ready.load(Ordering::Acquire) {
                if self
                    .fresh
                    .compare_exchange_weak(f, f + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(f);
                }
                continue;
            }
            // A failed arena opens no more slabs: no lock to find that out.
            if self.failed.load(Ordering::Relaxed) || !self.grow(f, me) {
                return None;
            }
        }
    }

    /// Opens the slab after the open ones, unless another thread already
    /// did (`ready` is past `f`): allocates it, zeroes its frames, wires
    /// them when wiring, writes its head and publishes it. False: it could
    /// not be opened (out of memory, or an `mlock` failure, now or before).
    #[cold]
    fn grow(&self, f: usize, me: *const ArenaInner) -> bool {
        let _g = self.grow.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = self.ready.load(Ordering::Acquire);
        if ready > f {
            return true;
        }
        if self.failed.load(Ordering::Relaxed) || ready >= self.frames {
            return false;
        }
        // `ready` is a whole number of slabs here (it grows a slab at a
        // time, and only the last can be short).
        let k = ready / SLAB_FRAMES;
        let Some(entry) = self.slabs.get(k) else {
            return false;
        };
        // SAFETY: `SLAB_LAYOUT` has a non-zero size and a power-of-two
        // alignment.
        let Some(base) = NonNull::new(unsafe { std::alloc::alloc(SLAB_LAYOUT) }) else {
            return false;
        };
        let bytes = self.slab_bytes(k);
        // SAFETY: `bytes <= ARENA_SLAB = SLAB_HEAD_AT`: the slab's frames lie
        // in its allocation, just made and seen by no one else. Zeroed, they
        // are initialised (the bytes past them, up to the head, are never
        // read).
        unsafe { base.as_ptr().write_bytes(0, bytes) };
        if self.wire {
            if !wire_range(base.as_ptr(), bytes) {
                self.failed.store(true, Ordering::Relaxed);
                // SAFETY: `base` was allocated just above with `SLAB_LAYOUT`,
                // and nothing else has seen it.
                unsafe { std::alloc::dealloc(base.as_ptr(), SLAB_LAYOUT) };
                return false;
            }
            self.wired.fetch_add(bytes, Ordering::Relaxed);
        }
        // SAFETY: `base` is a fresh allocation of `SLAB_ALLOC` bytes,
        // aligned to `SLAB_ALIGN`, so `SLAB_HEAD_AT` into it (a multiple of
        // `SlabHead`'s alignment) lies a whole `SlabHead`, inside it; no one
        // else sees it until the directory entry is stored below.
        unsafe {
            base.as_ptr()
                .add(SLAB_HEAD_AT)
                .cast::<SlabHead>()
                .write(SlabHead {
                    arena: me,
                    first: ready,
                    next: SideTable([const { AtomicU32::new(0) }; SLAB_FRAMES]),
                });
        }
        // Release: a taker that sees `ready` (or the entry) past this slab
        // sees its head and zeroed frames.
        entry.store(base.as_ptr(), Ordering::Release);
        self.opened.fetch_add(1, Ordering::Relaxed);
        self.ready
            .store(ready + self.slab_frames(k), Ordering::Release);
        true
    }

    /// Takes `slot` back from a frame.
    fn give(&self, slot: usize) {
        self.free.push(slot, |s| self.link(s));
        #[cfg(gluon_canary)]
        if self.double.load(Ordering::Relaxed) {
            self.free.push(slot, |s| self.link(s));
        }
        self.out.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for ArenaInner {
    fn drop(&mut self) {
        for (k, entry) in self.slabs.iter().enumerate() {
            // `&mut self`: every other holder is gone (the `Arc`'s last
            // release synchronised with them).
            let Some(base) = NonNull::new(entry.load(Ordering::Relaxed)) else {
                continue;
            };
            // Every slab opened by an arena that wires was wired (a slab
            // that could not be is freed before it is published).
            if self.wire {
                unwire_range(base.as_ptr(), self.slab_bytes(k));
            }
            // SAFETY: `base` is slab `k`'s allocation, made with
            // `SLAB_LAYOUT` by `grow`; no frame of it is left (each held a
            // strong count of this value), so nothing reaches it after this,
            // its only free.
            unsafe { std::alloc::dealloc(base.as_ptr(), SLAB_LAYOUT) };
        }
    }
}

/// `mlock`s `len` bytes at `at` (macOS); false on failure, under the
/// [`WiredFrames::fail_mlock`] hook, and off macOS.
fn wire_range(at: *mut u8, len: usize) -> bool {
    if FAIL_MLOCK.load(Ordering::Relaxed) {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `[at, at + len)` is a slab's frames, inside its live
        // allocation; `mlock` only wires the pages (faulting them in) and
        // changes none of their bytes.
        unsafe { libc::mlock(at.cast_const().cast(), len) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, len);
        false
    }
}

/// `munlock`s `len` bytes at `at` (macOS); nothing for 0.
fn unwire_range(at: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `[at, at + len)` is a slab's wired frames, still
        // allocated; `munlock` only unwires them. A failure leaves the pages
        // wired until the free that follows returns them.
        let _ = unsafe { libc::munlock(at.cast_const().cast(), len) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = at;
}

/// Gives the arena frame at `frame` back to its arena and releases the
/// strong count of the arena it held. `frame` is the frame's untagged
/// pointer, as its arena handed it out.
fn give_back(frame: *mut u8) {
    let (arena, slot) = {
        // SAFETY: `frame` is an arena frame being dropped, which holds a
        // strong count of its arena (taken by `WiredFrames::take`), so its
        // slab is alive here; the head is not used past this block.
        let (base, head) = unsafe { slab_of(frame) };
        (
            head.arena,
            head.first + (frame.addr() - base.addr()) / ARENA_FRAME,
        )
    };
    // SAFETY: the frame holds a strong count of `arena`, so it is alive.
    let inner = unsafe { &*arena };
    inner.give(slot);
    // SAFETY: `arena` is `Arc::as_ptr` of the arena's `Arc`, and this
    // releases the one strong count the frame held (`take` leaked it). The
    // slot was given back first, so the arena's drop, if this is its last
    // count, sees every frame home.
    unsafe { Arc::decrement_strong_count(arena) };
}

/// An arena of 4 KiB cache frames, held in slabs allocated as frames are
/// first handed out and wired with `mlock` slab by slab. A slab holds at most
/// 1 MiB of frames (the last one may hold fewer), 16 KiB-aligned; slabs are
/// unwired (`munlock`) and freed only when the arena is dropped. `Send` and
/// `Sync`: any thread takes and returns frames.
///
/// - [`WiredFrames::take`] hands out a free frame, or `None` when every
///   frame is out (exhausted) or the slab it needs could not be opened (an
///   `mlock` failure, or out of memory): the caller then uses a plain boxed
///   frame.
/// - Dropping a [`WiredFrame`] gives it back to the arena it came from.
///   A frame keeps its arena's slabs alive, so it may outlive its
///   `WiredFrames`.
/// - Wiring happens only when asked (`wire`) and only on macOS; elsewhere
///   the slabs are allocated but never wired.
#[doc(hidden)]
pub struct WiredFrames {
    inner: Arc<ArenaInner>,
}

impl std::fmt::Debug for WiredFrames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WiredFrames")
            .field("capacity", &self.capacity())
            .field("available", &self.available())
            .field("slabs", &self.slab_count())
            .field("wired", &self.is_wired())
            .field("wired_bytes", &self.wired_bytes())
            .finish()
    }
}

/// One frame of a [`WiredFrames`] arena: 4,096 bytes at a 16 KiB-aligned
/// slab's 4 KiB-aligned address. Dropping it gives it back. A bare pointer
/// (8 bytes).
#[doc(hidden)]
pub struct WiredFrame {
    ptr: NonNull<u8>,
}

// SAFETY: a `WiredFrame` is the only holder of its 4,096 bytes (its arena
// hands a slot to one frame at a time, and takes it back only from its
// drop), like a `Box<[u8; 4096]>`; giving it back from another thread goes
// through the arena's atomics.
unsafe impl Send for WiredFrame {}
// SAFETY: as above; `&WiredFrame` gives shared access to the bytes only.
unsafe impl Sync for WiredFrame {}

impl std::fmt::Debug for WiredFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WiredFrame({:#x})", self.addr())
    }
}

impl WiredFrames {
    /// An arena of `frames` frames of 4 KiB. `wire`: wire each slab as it
    /// is opened (macOS only). Allocates no slab: only the directory of its
    /// slabs (8 bytes per MiB of frames). An `mlock` failure is never an
    /// error here. `frames = 0`, or more than the address space holds, is
    /// `InvalidInput`.
    pub fn new(frames: usize, wire: bool) -> io::Result<WiredFrames> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a frame arena of {frames} frames"),
            )
        };
        if frames == 0 || frames >= u32::MAX as usize {
            return Err(invalid());
        }
        frames
            .checked_mul(ARENA_FRAME)
            .filter(|&b| b <= isize::MAX as usize / 2)
            .ok_or_else(invalid)?;
        let wire = wire && cfg!(target_os = "macos");
        let inner = Arc::new(ArenaInner {
            frames,
            wire,
            free: FreeList::new(),
            slabs: (0..frames.div_ceil(SLAB_FRAMES))
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            fresh: AtomicUsize::new(0),
            ready: AtomicUsize::new(0),
            grow: Mutex::new(()),
            failed: AtomicBool::new(false),
            opened: AtomicUsize::new(0),
            wired: AtomicUsize::new(0),
            out: AtomicUsize::new(0),
            #[cfg(gluon_canary)]
            double: AtomicBool::new(false),
        });
        // Where the platform's mutex is allocated on first use, that happens
        // here rather than in the take that opens the first slab, so that
        // take allocates the slab alone.
        drop(inner.grow.lock().unwrap_or_else(PoisonError::into_inner));
        Ok(WiredFrames { inner })
    }

    /// The number of frames the arena holds.
    pub fn capacity(&self) -> usize {
        self.inner.frames
    }

    /// The number of frames not handed out now.
    pub fn available(&self) -> usize {
        self.inner.frames.saturating_sub(self.frames_out())
    }

    /// The number of frames handed out now and not given back.
    pub fn frames_out(&self) -> usize {
        self.inner.out.load(Ordering::Relaxed)
    }

    /// The number of slabs opened (allocated) so far.
    pub fn slab_count(&self) -> usize {
        self.inner.opened.load(Ordering::Relaxed)
    }

    /// A free frame (its bytes are whatever its last holder left, zero if
    /// none), or `None`: the arena is exhausted, or the slab the frame lies
    /// in could not be opened.
    pub fn take(&self) -> Option<WiredFrame> {
        let inner = &*self.inner;
        let slot = inner.take_slot(Arc::as_ptr(&self.inner))?;
        let Some(ptr) = inner.frame(slot) else {
            // A slot handed out lies in an opened slab; not so would be a
            // bug, and leaks the slot.
            debug_assert!(false, "arena slot {slot} in no open slab");
            return None;
        };
        // Leaked here, released by `give_back` when the frame is dropped.
        std::mem::forget(Arc::clone(&self.inner));
        inner.out.fetch_add(1, Ordering::Relaxed);
        Some(WiredFrame { ptr })
    }

    /// Whether the arena wires its frames: asked to, on macOS, and no
    /// `mlock` of it has failed.
    pub fn is_wired(&self) -> bool {
        self.inner.wire && !self.inner.failed.load(Ordering::Relaxed)
    }

    /// The bytes of the slabs wired now (whole slabs).
    pub fn wired_bytes(&self) -> usize {
        self.inner.wired.load(Ordering::Relaxed)
    }

    /// The frames of the first slab: `min(capacity, 256) × 4,096` bytes
    /// from a 16 KiB-aligned start, the whole arena's when it is one slab;
    /// empty (`0..0`) until the first frame is taken. Since the slabs are
    /// allocated one at a time, an arena of several slabs is not one range:
    /// see [`WiredFrames::slab_regions`].
    pub fn region(&self) -> std::ops::Range<usize> {
        self.slab_regions().into_iter().next().unwrap_or(0..0)
    }

    /// Each opened slab's frames, in slot order: a slab's range is
    /// 16 KiB-aligned and holds `min(256, capacity - 256 × k)` frames.
    pub fn slab_regions(&self) -> Vec<std::ops::Range<usize>> {
        (0..self.inner.slabs.len())
            .map_while(|k| {
                let (base, _) = self.inner.slab(k)?;
                let start = base.as_ptr().addr();
                Some(start..start + self.inner.slab_frames(k) * ARENA_FRAME)
            })
            .collect()
    }

    /// Whether `frame` is one of this arena's frames.
    #[inline]
    pub fn owns(&self, frame: &PageFrame) -> bool {
        if !frame.is_arena() {
            return false;
        }
        // SAFETY: an arena `PageFrame` is a frame some arena handed out,
        // which it keeps alive while `frame` is borrowed.
        let (_, head) = unsafe { slab_of(frame.frame().cast()) };
        std::ptr::eq(head.arena, Arc::as_ptr(&self.inner))
    }

    /// Test hook: while `on`, every `mlock` any arena of this process
    /// attempts fails (as if the wired limit were reached).
    pub fn fail_mlock(on: bool) {
        FAIL_MLOCK.store(on, Ordering::Relaxed);
    }

    /// Canary `ArenaDoubleHandout` (`--cfg gluon_canary` only): while `on`,
    /// a frame given back to this arena goes onto its free list twice, so
    /// it can be handed out to two holders at once.
    #[cfg(gluon_canary)]
    pub fn plant_double_handout(&self, on: bool) {
        self.inner.double.store(on, Ordering::Relaxed);
    }
}

impl Drop for WiredFrame {
    /// Gives the frame back to its arena.
    fn drop(&mut self) {
        give_back(self.ptr.as_ptr());
    }
}

impl WiredFrame {
    /// The frame's address.
    pub fn addr(&self) -> usize {
        self.ptr.as_ptr().addr()
    }
}

impl Deref for WiredFrame {
    type Target = [u8; 4096];
    fn deref(&self) -> &[u8; 4096] {
        // SAFETY: `ptr` is 4,096 bytes inside a live slab (the frame holds
        // a strong count of its arena), initialised (the slab is zeroed when
        // allocated and only ever written whole bytes), and held by this
        // frame alone; the borrow is tied to `&self`.
        unsafe { &*self.ptr.as_ptr().cast::<[u8; 4096]>() }
    }
}

impl DerefMut for WiredFrame {
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        // SAFETY: as in `deref`; `&mut self` makes the borrow unique.
        unsafe { &mut *self.ptr.as_ptr().cast::<[u8; 4096]>() }
    }
}

/// A 4 KiB-aligned page frame of the engine's cache: an arena frame
/// ([`WiredFrame`], converted with `From`) or a frame of its own on the heap
/// ([`PageFrame::zeroed`]). One pointer (8 bytes), its low bit telling the two
/// apart. Derefs to the frame's 4,096 bytes; dropping it gives an arena frame
/// back and frees a heap one. A clone is a heap frame with the same bytes.
#[doc(hidden)]
pub struct PageFrame {
    /// The frame's address, `| ARENA_TAG` for an arena frame.
    ptr: NonNull<u8>,
}

// SAFETY: as for `WiredFrame`: a `PageFrame` is the only holder of its
// bytes, whether from an arena or the heap.
unsafe impl Send for PageFrame {}
// SAFETY: as above.
unsafe impl Sync for PageFrame {}

/// A heap frame's layout.
const HEAP_FRAME: Layout = match Layout::from_size_align(ARENA_FRAME, ARENA_FRAME) {
    Ok(l) => l,
    Err(_) => panic!("4 KiB at 4 KiB is a layout"),
};

impl PageFrame {
    /// A zeroed frame on the heap. Aborts on allocation failure, as
    /// `Box::new` does.
    pub fn zeroed() -> PageFrame {
        // SAFETY: `HEAP_FRAME` has a non-zero size and a power-of-two
        // alignment.
        let p = unsafe { std::alloc::alloc_zeroed(HEAP_FRAME) };
        let Some(ptr) = NonNull::new(p) else {
            std::alloc::handle_alloc_error(HEAP_FRAME)
        };
        PageFrame { ptr }
    }

    /// Whether the frame came from an arena.
    #[inline]
    pub fn is_arena(&self) -> bool {
        self.ptr.as_ptr().addr() & ARENA_TAG != 0
    }

    /// The frame's address.
    #[inline]
    pub fn addr(&self) -> usize {
        self.ptr.as_ptr().addr() & !ARENA_TAG
    }

    #[inline(always)]
    fn frame(&self) -> *mut [u8; 4096] {
        self.ptr.as_ptr().map_addr(|a| a & !ARENA_TAG).cast()
    }
}

impl From<WiredFrame> for PageFrame {
    #[inline]
    fn from(f: WiredFrame) -> PageFrame {
        let f = std::mem::ManuallyDrop::new(f);
        PageFrame {
            ptr: f.ptr.map_addr(|a| a | ARENA_TAG),
        }
    }
}

impl Clone for PageFrame {
    fn clone(&self) -> PageFrame {
        let mut c = PageFrame::zeroed();
        c.copy_from_slice(&self[..]);
        c
    }
}

impl Drop for PageFrame {
    fn drop(&mut self) {
        if self.is_arena() {
            give_back(self.frame().cast());
        } else {
            // SAFETY: an untagged pointer came from `zeroed`'s
            // `alloc_zeroed(HEAP_FRAME)`, freed only here.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), HEAP_FRAME) };
        }
    }
}

impl std::fmt::Debug for PageFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PageFrame({:#x}, {})",
            self.addr(),
            if self.is_arena() { "arena" } else { "heap" }
        )
    }
}

impl Deref for PageFrame {
    type Target = [u8; 4096];
    #[inline(always)]
    fn deref(&self) -> &[u8; 4096] {
        // SAFETY: the untagged pointer is a live, initialised 4,096-byte
        // frame (an arena frame, whose arena the frame keeps alive, or a
        // zeroed heap frame) held by this value alone; the borrow is tied
        // to `&self`.
        unsafe { &*self.frame() }
    }
}

impl DerefMut for PageFrame {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        // SAFETY: as in `deref`; `&mut self` makes the borrow unique.
        unsafe { &mut *self.frame() }
    }
}

/// `vm_region_basic_info_data_64_t` (`<mach/vm_region.h>`, packed to 4).
#[cfg(target_os = "macos")]
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
struct VmRegionBasicInfo64 {
    protection: libc::c_int,
    max_protection: libc::c_int,
    inheritance: libc::c_uint,
    shared: libc::c_int,
    reserved: libc::c_int,
    offset: u64,
    behavior: libc::c_int,
    user_wired_count: u16,
}

/// `VM_REGION_BASIC_INFO_64`.
#[cfg(target_os = "macos")]
const VM_REGION_BASIC_INFO_64: libc::c_int = 9;

#[cfg(target_os = "macos")]
// SAFETY: these are the declarations of `<mach/mach_vm.h>` and
// `<mach/mach_init.h>` (libsystem_kernel), with the types `libc` gives for
// `mach_port_t` and `kern_return_t`.
unsafe extern "C" {
    static mach_task_self_: libc::mach_port_t;
    fn mach_vm_region(
        target_task: libc::mach_port_t,
        address: *mut u64,
        size: *mut u64,
        flavor: libc::c_int,
        info: *mut libc::c_int,
        info_cnt: *mut libc::mach_msg_type_number_t,
        object_name: *mut libc::mach_port_t,
    ) -> libc::kern_return_t;
}

/// A test oracle: whether every byte of `[addr, addr + len)` lies in VM
/// regions of this process that are wired by the user (`user_wired_count > 0`,
/// what `mlock` raises), through `mach_vm_region(VM_REGION_BASIC_INFO_64)`. An
/// address in no region is not wired. Only queries: `addr` is never
/// dereferenced. `len = 0` or a range past the address space is
/// `InvalidInput`.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn vm_wired(addr: usize, len: usize) -> io::Result<bool> {
    let end = addr
        .checked_add(len)
        .filter(|_| len > 0)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "an empty or wrapping range"))?;
    let end = end as u64;
    let mut at = addr as u64;
    while at < end {
        let mut region = at;
        let mut size = 0u64;
        let mut info = VmRegionBasicInfo64::default();
        let mut count = (std::mem::size_of::<VmRegionBasicInfo64>() / 4) as libc::c_uint;
        let mut object: libc::mach_port_t = 0;
        // SAFETY: `mach_task_self_` is the task port libsystem initialises
        // before `main`; reading it is a plain load. Every pointer passed
        // points at a live local of the type the call writes (`info` is
        // `count` 4-byte words, the size of the basic info flavour), and
        // the kernel keeps none of them after the call.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &raw mut region,
                &raw mut size,
                VM_REGION_BASIC_INFO_64,
                (&raw mut info).cast(),
                &raw mut count,
                &raw mut object,
            )
        };
        if kr != 0 || region > at || size == 0 {
            // No region at `at` (the next one starts later, or none does).
            return Ok(false);
        }
        let wired = info.user_wired_count;
        if wired == 0 {
            return Ok(false);
        }
        at = region.saturating_add(size);
    }
    Ok(true)
}
