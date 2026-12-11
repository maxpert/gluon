//! [`Fs`] over the operating system's files.

use std::collections::hash_map::RandomState;
use std::fs::{self, File, OpenOptions};
use std::hash::BuildHasher;
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Fs, ReadableFile, WritableFile};

// RED STUB (slice 012): the uncached mode calls `gluon_sys`.
use gluon_sys as _;

/// Real files through `std::fs`. Writes are buffered in user space up to
/// 1 MiB and flushed on [`WritableFile::sync`].
#[derive(Debug, Default, Clone, Copy)]
pub struct StdFs;

const WRITE_BUFFER: usize = 1 << 20;

impl StdFs {
    /// Real files whose table reads and writes bypass the OS page cache
    /// (slice 012): `F_NOCACHE` on macOS, `O_DIRECT` (or
    /// `posix_fadvise(DONTNEED)` after each read) on Linux. Every byte read
    /// or written is the same as through [`StdFs`].
    ///
    /// RED STUB (slice 012 red commit).
    pub fn uncached() -> Arc<dyn Fs> {
        todo!("slice 012: StdFs::uncached")
    }
}

#[derive(Debug)]
struct StdWritable {
    file: File,
    buf: Vec<u8>,
    len: u64,
}

impl WritableFile for StdWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        if self.buf.len() + data.len() > WRITE_BUFFER && !self.buf.is_empty() {
            self.file.write_all(&self.buf)?;
            self.buf.clear();
        }
        if data.len() >= WRITE_BUFFER {
            self.file.write_all(data)?;
        } else {
            self.buf.extend_from_slice(data);
        }
        self.len += data.len() as u64;
        Ok(())
    }

    fn sync(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            self.file.write_all(&self.buf)?;
            self.buf.clear();
        }
        // On Apple platforms std issues F_FULLFSYNC here, which is what
        // reaches stable media; plain fsync does not.
        self.file.sync_data()
    }

    fn len(&self) -> u64 {
        self.len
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
    fn len(&self) -> u64 {
        self.len
    }
}

impl Fs for StdFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        fs::create_dir_all(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        Ok(Box::new(StdWritable {
            file,
            buf: Vec::with_capacity(64 << 10),
            len: 0,
        }))
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Arc::new(StdReadable { file, len }))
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
