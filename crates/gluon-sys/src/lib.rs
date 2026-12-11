//! The OS calls the Gluon storage engine needs that `std` does not offer
//! (slice 012). Every `unsafe` block lives here, with a `// SAFETY:`
//! comment.
//!
//! macOS: `F_NOCACHE` turns the unified buffer cache off for I/O through
//! one descriptor. The flag cannot be read back with a dedicated `fcntl`
//! command, but `F_GETFL` reports it as the `FNOCACHE` bit (`0x40000`,
//! checked on Darwin 27), which [`nocache`] exposes so tests can assert it.
//!
//! Linux: [`drop_cached`] asks the kernel to drop a range's clean pages
//! (`posix_fadvise(DONTNEED)`); it drops only whole pages inside the
//! range. Since slice 015 the uncached `StdFs` opens table files for
//! reading with `O_DIRECT` ([`open_direct`]) and reads them aligned; it
//! falls back to `drop_cached` after each (now aligned, so effective)
//! read where `O_DIRECT` cannot be opened, and after each table sync.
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
/// uncached read on a RAM disk (slice 015 report).
#[cfg(target_os = "macos")]
const MACOS_MEMORY_FROM_FS_BLOCK: bool = true;

/// The alignment direct I/O needs on the file system of `fd`, a file or a
/// directory (slice 015, requirement 1):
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

/// A zero-filled heap buffer whose address is a multiple of its alignment
/// (slice 015). Derefs to `[u8]` of exactly the length asked for. `Send`
/// and `Sync`, so a cached block can hold one.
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

impl AlignedBuf {
    /// `len` zero bytes at an address that is a multiple of `align`.
    /// `align` must be a power of two, and `len` rounded up to `align`
    /// must fit in an `isize`; otherwise this is an `InvalidInput` error,
    /// not a panic. `len = 0` is allowed. An allocation failure is an
    /// `OutOfMemory` error.
    pub fn zeroed(len: usize, align: usize) -> io::Result<AlignedBuf> {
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
            return Ok(AlignedBuf {
                ptr: NonNull::new(std::ptr::without_provenance_mut(align)).ok_or_else(invalid)?,
                len,
                align,
            });
        }
        // SAFETY: `layout` has a non-zero size (`len > 0`) and a valid
        // power-of-two alignment (checked by `Layout::from_size_align`).
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(p).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("aligned buffer of {len} B at alignment {align}"),
            )
        })?;
        Ok(AlignedBuf { ptr, len, align })
    }

    /// The alignment the buffer was allocated with.
    pub fn align(&self) -> usize {
        self.align
    }

    /// A copy of `src` at an address that is a multiple of `align`, of
    /// exactly `src.len()` bytes (slice 022, requirement 5). The bytes are
    /// copied into fresh memory, never zeroed first. Errors as
    /// [`AlignedBuf::zeroed`]: `InvalidInput` for an `align` that is not a
    /// power of two or a length that, rounded up to `align`, does not fit
    /// an `isize`; `OutOfMemory` if the allocation fails. `src` empty is
    /// allowed.
    pub fn copy_from(src: &[u8], align: usize) -> io::Result<AlignedBuf> {
        let _ = (src, align);
        todo!("slice 022: AlignedBuf::copy_from")
    }

    /// `len` bytes at an address that is a multiple of `align`, for reads
    /// to fill, never zeroed first (slice 022, requirement 5). See
    /// [`ReadBuf`] for the fill-or-error contract. Errors as
    /// [`AlignedBuf::zeroed`].
    pub fn for_read(len: usize, align: usize) -> io::Result<ReadBuf> {
        let _ = (len, align);
        todo!("slice 022: AlignedBuf::for_read")
    }
}

/// An aligned buffer that reads fill from the front, made by
/// [`AlignedBuf::for_read`] (slice 022). Its first [`ReadBuf::filled`]
/// bytes are initialised and readable; the rest are not, and safe code can
/// never observe them: a `ReadBuf` does not deref to `[u8]`, and
/// [`ReadBuf::finish`] either errors (the buffer is freed) or writes zeros
/// over the unfilled tail before handing out the [`AlignedBuf`]. A
/// `ReadBuf` dropped unfinished, after a failed read for one, frees its
/// memory and exposes nothing.
#[derive(Debug)]
pub struct ReadBuf {
    // Stub (slice 022 red tests): the implementation picks the fields.
    _buf: AlignedBuf,
    _filled: usize,
}

impl ReadBuf {
    /// The buffer's length: what [`ReadBuf::finish`] returns.
    pub fn len(&self) -> usize {
        todo!("slice 022: ReadBuf::len")
    }

    /// Whether the buffer's length is 0.
    pub fn is_empty(&self) -> bool {
        todo!("slice 022: ReadBuf::is_empty")
    }

    /// The alignment the buffer was allocated with.
    pub fn align(&self) -> usize {
        todo!("slice 022: ReadBuf::align")
    }

    /// The address of the buffer's first byte (a multiple of `align` when
    /// `len > 0`). Never dereferenced by safe code.
    pub fn as_ptr(&self) -> *const u8 {
        todo!("slice 022: ReadBuf::as_ptr")
    }

    /// How many bytes from the front are filled.
    pub fn filled(&self) -> usize {
        todo!("slice 022: ReadBuf::filled")
    }

    /// The filled bytes, `[0, filled)`.
    pub fn filled_bytes(&self) -> &[u8] {
        todo!("slice 022: ReadBuf::filled_bytes")
    }

    /// Copies `src` to `[filled, filled + src.len())` and advances
    /// `filled`. If `src` does not fit in what is left, this is an
    /// `InvalidInput` error and nothing is written.
    pub fn fill_from(&mut self, src: &[u8]) -> io::Result<()> {
        let _ = src;
        todo!("slice 022: ReadBuf::fill_from")
    }

    /// One `pread(2)` of up to `len - filled` bytes at `offset` of `fd`
    /// into `[filled, len)`, as [`pread`] (and recorded like it by
    /// [`record_preads`], with `len - filled` as the length asked for and
    /// the address of byte `filled`). Advances `filled` by the count read
    /// and returns it: short, or 0, only at the end of the file. An error
    /// leaves `filled` unchanged.
    #[cfg(unix)]
    pub fn pread(&mut self, fd: BorrowedFd<'_>, offset: u64) -> io::Result<usize> {
        let _ = (fd, offset);
        todo!("slice 022: ReadBuf::pread")
    }

    /// Ends the fill. Fewer than `min` bytes filled (a `min` above `len`
    /// included) is an `UnexpectedEof` error, and the buffer is freed.
    /// Otherwise the bytes `[filled, len)` are set to 0 and the whole
    /// `len`-byte buffer is returned; `finish(len)` is the strict
    /// fill-or-error form.
    pub fn finish(self, min: usize) -> io::Result<AlignedBuf> {
        let _ = min;
        todo!("slice 022: ReadBuf::finish")
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        // SAFETY: `len > 0`, so `ptr` came from `alloc_zeroed` with this
        // very layout (`zeroed` checked it, and neither field changes),
        // and it is freed only here, once.
        unsafe {
            std::alloc::dealloc(
                self.ptr.as_ptr(),
                Layout::from_size_align_unchecked(self.len, self.align),
            );
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: for `len > 0`, `ptr` is a live allocation of `len` bytes,
        // all initialised (zeroed at allocation, later written only through
        // `deref_mut`), owned by `self` and borrowed here for `&self`'s
        // lifetime. For `len = 0`, `ptr` is non-null and aligned, which is
        // all an empty slice needs.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `deref`; `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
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
/// the count read, which is short only at the end of the file (0 at or
/// past it). An offset that does not fit `off_t` is an error. `EINTR` is
/// retried inside the call; it is still one call.
///
/// While [`record_preads`] runs on this thread, the call is recorded.
#[cfg(unix)]
pub fn pread(fd: BorrowedFd<'_>, buf: &mut [u8], offset: u64) -> io::Result<usize> {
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
                len: buf.len(),
                addr: buf.as_ptr() as usize,
            });
        }
    });
    loop {
        // SAFETY: `fd` is a descriptor borrowed open for this call; `buf`
        // is a live, writable slice of `buf.len()` bytes, the most `pread`
        // writes. The kernel keeps no pointer after the call.
        let r = unsafe { libc::pread(raw, buf.as_mut_ptr().cast(), buf.len(), off) };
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
