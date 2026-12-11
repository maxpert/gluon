//! [`Fs`] over the operating system's files.
//!
//! [`StdFs::uncached`] (slice 012) is the same file system with the OS page
//! cache bypassed for table files (`*.gtb`), so every cached table byte is
//! inside the process, in the block cache:
//!
//! - macOS: `F_NOCACHE` on the descriptor of every table file opened or
//!   created, for reads and writes alike.
//! - Linux: not `O_DIRECT`, whose alignment rules the engine's unaligned
//!   block reads do not meet yet. The slice allows the fallback taken
//!   instead: `posix_fadvise(DONTNEED)` on the range after each table read,
//!   and on the whole file after each table sync.
//!   - `DONTNEED` drops only the whole pages inside the range. A block
//!     rarely covers whole pages (blocks are about 4 KiB at unaligned
//!     offsets), so the per-read drop mostly leaves the pages it read in
//!     the page cache. Only the whole-file drop after a table sync is
//!     reliably effective (the pages are clean then).
//!   - So Linux's uncached mode is **not** equivalent to RocksDB's
//!     `use_direct_reads`: table reads still fill the page cache, outside
//!     the process. A like-for-like Linux comparison needs `O_DIRECT` with
//!     aligned reads, which is still to come.
//! - Other platforms: the same as [`StdFs`].
//!
//! The WAL, the manifest and every other file are opened as by [`StdFs`].

use std::collections::hash_map::RandomState;
use std::fs::{self, File, OpenOptions};
use std::hash::BuildHasher;
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Fs, ReadableFile, WritableFile};

/// Real files through `std::fs`. Appends are buffered in user space up to
/// 1 MiB; [`WritableFile::flush`] hands the buffer to the kernel in one
/// `write(2)`, [`WritableFile::sync`] does the same and then syncs, and
/// dropping a writer flushes it (errors ignored). An append that fills the
/// buffer writes it out first, and one of 1 MiB or more goes straight to
/// the kernel.
#[derive(Debug, Default, Clone, Copy)]
pub struct StdFs;

const WRITE_BUFFER: usize = 1 << 20;

impl StdFs {
    /// Real files whose table reads and writes bypass the OS page cache
    /// (slice 012): `F_NOCACHE` on macOS, `O_DIRECT` (or
    /// `posix_fadvise(DONTNEED)` after each read) on Linux. Every byte read
    /// or written is the same as through [`StdFs`].
    ///
    /// Table files are the ones named `*.gtb`. Linux takes the
    /// `posix_fadvise` fallback, which drops only whole pages and so is
    /// not equivalent to direct reads (see the module notes). The WAL and
    /// the manifest are opened as by [`StdFs`].
    pub fn uncached() -> Arc<dyn Fs> {
        Arc::new(UncachedStdFs)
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

    fn open_file(path: &Path, uncached: bool) -> io::Result<Arc<dyn ReadableFile>> {
        let file = File::open(path)?;
        if uncached {
            bypass_page_cache(&file)?;
        }
        let len = file.metadata()?.len();
        Ok(Arc::new(StdReadable {
            file,
            len,
            uncached,
        }))
    }
}

/// Whether `path` names a table file, the only files [`StdFs::uncached`]
/// opens uncached.
fn is_table(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gtb")
}

/// macOS: sets `F_NOCACHE` on `file`'s descriptor.
#[cfg(target_os = "macos")]
fn bypass_page_cache(file: &File) -> io::Result<()> {
    use std::os::fd::AsFd;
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
    use std::os::fd::AsFd;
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
    /// A table file opened through [`StdFs::uncached`].
    uncached: bool,
}

impl ReadableFile for StdReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let r = self.file.read_exact_at(buf, offset);
        if self.uncached {
            drop_cached(&self.file, offset, buf.len() as u64);
        }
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

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        StdFs::create_file(path, false)
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        StdFs::open_file(path, false)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        fs::rename(from, to)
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
        // `RandomState` keys are seeded from the OS once per thread and
        // stepped for each new instance; the process-wide counter makes two
        // draws differ even if two instances ever shared keys.
        static DRAWS: AtomicU64 = AtomicU64::new(0);
        RandomState::new().hash_one(DRAWS.fetch_add(1, Ordering::Relaxed))
    }
}

/// [`StdFs`] with table files read and written around the OS page cache;
/// see [`StdFs::uncached`] and the module notes. Every other call is
/// [`StdFs`]'s.
#[derive(Debug, Default, Clone, Copy)]
struct UncachedStdFs;

impl Fs for UncachedStdFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        StdFs.create_dir_all(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        StdFs::create_file(path, is_table(path))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        StdFs::open_file(path, is_table(path))
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        StdFs.rename(from, to)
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
}
