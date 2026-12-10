//! Pages in a file: every lookup reads its pages through `Fs`, as M0's
//! `Table::get` reads its blocks (no cache). For the spike's file run.
//!
//! Each page read is verified as design 03 §1.2 and §1.6 require at
//! page-in: the checksum, the trailer's page number and type, the header,
//! and the O(n) structure rules. The fence index and a copy of each page's
//! first key (the tie source, standing in for cached index pages) are held
//! in memory.
//!
//! **Filter.** By default the page file gets the same filter M0's table
//! has: M0's own `GF1` code (`gluon_storage::testing::build_filter` and
//! `FilterReader`, reused unchanged), over `key_hash` of every distinct user
//! key, at M0's default 10 bits per key, held in memory, and probed first
//! in [`FilePages::get`], before the fence search, as `Table::get` probes it
//! before its index search. M0 builds its filter when it writes the table
//! and loads it at open; the spike builds it at open from the data pages,
//! which gives the same bits. [`FilePages::open_unfiltered`] leaves it out.

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, ReadableFile};
use gluon_storage::key::{key_hash, tag};
use gluon_storage::testing::{DEFAULT_MILLIBITS_PER_KEY, FilterReader, build_filter};
use gluon_storage::{Error, Result};

use super::fence::Separators;
use super::layout::{FLAG_CONT_PREV, PageView, Step, verify_trailer};
use super::lookup::found;
use super::{FenceIndex, Found, Kernels, PAGE_SIZE, Page, PageSet, Seq};

/// A page file opened for lookups.
#[derive(Debug)]
pub struct FilePages {
    file: Arc<dyn ReadableFile>,
    fences: FenceIndex,
    seps: Separators,
    pages: usize,
    /// The `GF1` filter (M0's format and code), if built.
    filter: Option<Vec<u8>>,
}

/// Pages read per call while opening.
const OPEN_CHUNK_PAGES: usize = 256;

impl FilePages {
    /// Writes every page of `set`, in order, to a new file at `path`, and
    /// syncs it. Page `i` is at byte `i * 4096`.
    pub fn write(fs: &Arc<dyn Fs>, path: &Path, set: &PageSet) -> Result<()> {
        let mut f = fs.create(path)?;
        let mut buf = Vec::with_capacity(OPEN_CHUNK_PAGES * PAGE_SIZE);
        for chunk in set.pages().chunks(OPEN_CHUNK_PAGES) {
            buf.clear();
            for p in chunk {
                buf.extend_from_slice(p.bytes());
            }
            f.append(&buf)?;
        }
        f.sync()?;
        Ok(())
    }

    /// Opens a page file: reads and verifies every page once, in order, and
    /// builds the fence index and separator copy from the first keys. The
    /// read also leaves the file in the OS cache.
    pub fn open(fs: &Arc<dyn Fs>, path: &Path) -> Result<FilePages> {
        Self::open_with(fs, path, Some(DEFAULT_MILLIBITS_PER_KEY))
    }

    /// As [`FilePages::open`], without a filter: every lookup reads a page.
    pub fn open_unfiltered(fs: &Arc<dyn Fs>, path: &Path) -> Result<FilePages> {
        Self::open_with(fs, path, None)
    }

    /// Opens a page file; with `Some(millibits_per_key)`, also builds the
    /// `GF1` filter over every distinct user key.
    pub fn open_with(
        fs: &Arc<dyn Fs>,
        path: &Path,
        filter_millibits_per_key: Option<u32>,
    ) -> Result<FilePages> {
        let file = fs.open(path)?;
        let len = file.len();
        if len == 0 || len % PAGE_SIZE as u64 != 0 {
            return Err(Error::Corruption(format!(
                "page file of {len} bytes is not a whole number of pages"
            )));
        }
        let pages = usize::try_from(len / PAGE_SIZE as u64)
            .ok()
            .filter(|&p| u32::try_from(p).is_ok())
            .ok_or_else(|| Error::Corruption("page file too large".into()))?;
        let mut firsts = Vec::with_capacity(pages);
        let mut cont = Vec::with_capacity(pages);
        let mut buf = vec![0u8; OPEN_CHUNK_PAGES * PAGE_SIZE];
        let mut hashes = Vec::new();
        let mut last_key: Option<Vec<u8>> = None;
        let mut p = 0usize;
        while p < pages {
            let k = (pages - p).min(OPEN_CHUNK_PAGES);
            let chunk = &mut buf[..k * PAGE_SIZE];
            file.read_exact_at((p * PAGE_SIZE) as u64, chunk)?;
            for (j, bytes) in chunk.as_chunks::<PAGE_SIZE>().0.iter().enumerate() {
                verify_trailer(bytes, (p + j) as u32)?;
                let v = PageView::parse(bytes)?;
                v.validate()?;
                firsts.push(v.key(0)?);
                cont.push(v.flags & FLAG_CONT_PREV != 0);
                if filter_millibits_per_key.is_some() {
                    for i in 0..v.n {
                        let key = v.key(i)?;
                        if last_key.as_deref() != Some(key.as_slice()) {
                            hashes.push(key_hash(&key));
                            last_key = Some(key);
                        }
                    }
                }
            }
            p += k;
        }
        if firsts.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::Corruption("page first keys out of order".into()));
        }
        Ok(FilePages {
            file,
            fences: FenceIndex::from_first_keys(&firsts, &cont),
            seps: Separators::from_keys(&firsts),
            pages,
            filter: filter_millibits_per_key.map(|m| build_filter(&hashes, m)),
        })
    }

    /// Number of pages.
    pub fn len(&self) -> usize {
        self.pages
    }

    pub fn is_empty(&self) -> bool {
        self.pages == 0
    }

    pub fn fences(&self) -> &FenceIndex {
        &self.fences
    }

    pub fn separators(&self) -> &Separators {
        &self.seps
    }

    /// Bytes of the in-memory filter (0 without one).
    pub fn filter_bytes(&self) -> usize {
        self.filter.as_ref().map_or(0, Vec::len)
    }

    /// The page where a lookup of `key` starts.
    pub fn locate(&self, key: &[u8], kernels: &Kernels) -> usize {
        self.fences.search_by(&self.seps, key, kernels, &mut 0)
    }

    /// Reads page `p` into `frame` and verifies it.
    fn read(&self, p: usize, frame: &mut Page) -> Result<()> {
        self.file
            .read_exact_at((p * PAGE_SIZE) as u64, frame.bytes_mut())?;
        verify_trailer(frame.bytes(), p as u32)?;
        PageView::parse(frame.bytes())?.validate()
    }

    /// The newest version of `key` with `seq <= snapshot`. Reads the located
    /// page into `frame`, and the following pages while the key's versions
    /// continue; the result borrows the last page read.
    pub fn get<'b>(
        &self,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
        frame: &'b mut Page,
    ) -> Result<Option<Found<'b>>> {
        if self.pages == 0 {
            return Ok(None);
        }
        let hash = key_hash(key);
        if let Some(f) = &self.filter
            && !FilterReader::parse(f)?.may_contain(hash)
        {
            return Ok(None);
        }
        let t = tag(hash);
        let mut p = self.locate(key, kernels);
        self.read(p, frame)?;
        let mut step = PageView::parse(frame.bytes())?.search(key, t, snapshot, kernels)?;
        let i = loop {
            match step {
                Step::Found(i) => break i,
                Step::Miss => return Ok(None),
                Step::Continue => {
                    p += 1;
                    if p >= self.pages {
                        return Ok(None);
                    }
                    self.read(p, frame)?;
                    step = PageView::parse(frame.bytes())?.search_continued(snapshot)?;
                }
            }
        };
        let frame: &'b Page = frame;
        found(&PageView::parse(frame.bytes())?, i).map(Some)
    }
}
