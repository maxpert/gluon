//! Where the pages of a table that is being written go, and what its builder
//! holds until then.

use std::path::Path;
use std::sync::Arc;

use super::pages::PageBuf;
use crate::error::Result;
use crate::fs::{Fs, WritableFile};

/// Where a table's pages go, append-only, in logical page order. An error
/// poisons the build: the builder returns it and must not be used again.
pub trait PageSink {
    /// Appends one page as the next logical page.
    fn append(&mut self, page: &PageBuf) -> Result<()>;

    /// Appends `pages` as the next logical pages, in order. The builder
    /// hands over closed frames in runs of at least [`DRAIN_PAGES`] pages,
    /// and the filter and each index level whole, so a file sink makes one write per run. By
    /// default, `append` per page.
    fn append_pages(&mut self, pages: &[PageBuf]) -> Result<()> {
        pages.iter().try_for_each(|p| self.append(p))
    }

    /// Called once, after the footer: a file sink syncs here.
    fn finish(&mut self) -> Result<()>;
}

/// The builder hands closed frames to its sink once they hold this many
/// pages (64 KiB), so a sink sees runs of pages rather than single pages
/// even when every frame is one page. Bounded, so the builder's memory
/// stays flat.
pub const DRAIN_PAGES: usize = 16;

/// A sink that keeps the pages in memory (for tests).
#[derive(Debug, Default)]
pub struct MemSink {
    pub pages: Vec<PageBuf>,
}

impl PageSink for MemSink {
    fn append(&mut self, page: &PageBuf) -> Result<()> {
        self.pages.push(*page);
        Ok(())
    }

    fn append_pages(&mut self, pages: &[PageBuf]) -> Result<()> {
        self.pages.extend_from_slice(pages);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A sink that appends to a new file through [`Fs`]; `finish` syncs the
/// file. The directory entry is the caller's to sync (`sync_dir`).
#[derive(Debug)]
pub struct FileSink {
    file: Box<dyn WritableFile>,
}

impl FileSink {
    /// Creates the file at `path` (it must not exist).
    pub fn create(fs: &Arc<dyn Fs>, path: &Path) -> Result<FileSink> {
        Ok(FileSink {
            file: fs.create(path)?,
        })
    }
}

impl PageSink for FileSink {
    fn append(&mut self, page: &PageBuf) -> Result<()> {
        self.file.append(page)?;
        Ok(())
    }

    /// One `append` for the whole run (no copy: the pages are contiguous).
    fn append_pages(&mut self, pages: &[PageBuf]) -> Result<()> {
        if !pages.is_empty() {
            self.file.append(pages.as_flattened())?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.file.sync()?;
        Ok(())
    }
}

/// The caller's budget for what a builder buffers (large values given as bytes
/// are buffered and charged to the background share; those a compaction leaves
/// in its inputs, or a flush in its memtable, are not). The builder calls
/// `set` with its buffered bytes whenever they change, and `set(0)` when it is
/// finished or dropped.
pub trait BuildCharge: Send + std::fmt::Debug {
    fn set(&mut self, bytes: u64);
}

/// Calls its argument with each distinct key's `key_hash`: the filter's
/// input.
pub(crate) type KeyHashes<'f> = dyn FnMut(&mut dyn FnMut(u64)) + 'f;

/// Hashes per chunk of [`Hashes`]: 64 KiB.
pub(crate) const HASH_CHUNK: usize = 8192;

/// The distinct keys' `key_hash`es, in fixed chunks: the buffer
/// grows one chunk at a time.
#[derive(Debug, Default)]
pub(crate) struct Hashes {
    chunks: Vec<Vec<u64>>,
}

impl Hashes {
    pub(crate) fn push(&mut self, h: u64) {
        match self.chunks.last_mut() {
            Some(c) if c.len() < HASH_CHUNK => c.push(h),
            _ => {
                let mut c = Vec::with_capacity(HASH_CHUNK);
                c.push(h);
                self.chunks.push(c);
            }
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.chunks.iter().flatten().copied()
    }

    /// The bytes the chunks hold.
    pub(crate) fn held_bytes(&self) -> u64 {
        (self.chunks.len() * HASH_CHUNK * size_of::<u64>()
            + self.chunks.capacity() * size_of::<Vec<u64>>()) as u64
    }

    /// What the charge holds while adding: [`Hashes::held_bytes`], plus
    /// the next chunk when the next `push` allocates it, so that the charge
    /// covers a chunk before it exists.
    pub(crate) fn memory_bytes(&self) -> u64 {
        let ahead = match self.chunks.last() {
            Some(c) if c.len() < HASH_CHUNK => 0,
            _ => HASH_CHUNK * size_of::<u64>(),
        };
        self.held_bytes() + ahead as u64
    }
}

/// Gives `charge` `now`, when it is not what it holds.
pub(crate) fn set_charge(charge: &mut Option<Box<dyn BuildCharge>>, charged: &mut u64, now: u64) {
    if now != *charged
        && let Some(c) = charge.as_mut()
    {
        c.set(now);
        *charged = now;
    }
}
