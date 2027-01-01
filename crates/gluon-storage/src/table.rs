//! A table of frames (`frame.rs`): one file, written by
//! [`TableBuilder`] and read by [`Table`]. A store writes them when it flushes and
//! when it merges tables, and reads them by point reads, scans, iterators and
//! merges.
//!
//! ```text
//! frames
//! dictionaries
//! filter
//! range tombstones
//! note, if there are end values
//! index
//! footer
//! ```
//!
//! **One row** is one read of the first page of its frame and one unpacked block.
//! **An end value**, or a part of one, is one read of the pages of its pieces:
//! the index and the note, both in memory, say where they lie. The index
//! names the last row of a frame, and an end value is always that row's, so if it
//! is the wanted version, the frame need not be read.
//!
//! **In a store** a table is held in one of two forms, as every table is
//! (`table_cache`): Full, with its filter, index and note in memory, or as a
//! shell, which keeps the root page of its index and reads filter and index pages
//! through the block cache. A shell has no note, so it reads the frame of an end
//! value first. Its dictionaries are the table cache's.
//!
//! **A range** is read by `table/iter.rs`.
//!
//! The block cache holds value blocks, each unpacked and with the keys of its
//! rows in one entry, and unpacked pieces of end values (`table/read.rs`).

mod builder;
pub(crate) mod check;
mod index;
mod iter;
mod note;
mod read;
pub(crate) mod salvage;

pub use crate::frame::writer::ValueSource;
pub use crate::table_base::footer::{Footer, MAGIC, VERSION};
pub use builder::{BuiltTable, TableBuilder, TableOptions};
pub use read::{Got, Reader};

use std::sync::Arc;

use gluon_simd::Kernels;

use crate::compress::TableDict;
use crate::error::{Error, Result};
use crate::fs::ReadableFile;
use crate::page::{IndexPageView, ObjectIdentity, PAGE_SIZE, PageBuf};
use crate::planted::{Canary, planted};
use crate::range_del::FragList;
use crate::table_base::cached::{CachedPage, MetaPageStats, Shell};
use crate::table_base::dict::read_dict;
use crate::table_base::filter::check_filter;
use crate::table_base::pages::in_table;
use crate::table_base::range_dels::decode_section;

pub(crate) use index::{FrameRefs, Near, room};
pub(crate) use iter::{Bufs, EndAt, EndPlace, How, TableIter};
pub(crate) use note::put_record;
pub(crate) use read::{Ask, Dicts, Readers, clip};

use index::Index;
use note::Note;

/// Checks the footer `page` of the table `id` of `pages` pages.
#[doc(hidden)]
pub fn parse_footer(page: &PageBuf, pages: u32, id: &ObjectIdentity) -> Result<Footer> {
    Footer::parse(page, pages, id, gluon_simd::kernels())
}

fn corrupt(msg: impl std::fmt::Display) -> Error {
    Error::Corruption(format!("frame table: {msg}"))
}

/// An open frame table. Its filter, index, note and dictionaries are in memory.
#[derive(Debug)]
pub struct Table {
    footer: Footer,
    file: Arc<dyn ReadableFile>,
    k: &'static Kernels,
    /// The seed of its checksums.
    seed: u64,
    filter: Vec<PageBuf>,
    index: Index,
    note: Note,
    /// Slot `i + 1`.
    dicts: Vec<TableDict>,
    no_dict: TableDict,
    range_dels: Option<Arc<FragList>>,
    /// The table is held as a shell: no filter, index or note above.
    shell: Option<Box<Shell>>,
}

/// The last two pages of a frame table, read and checked: the footer and the
/// root page of the index.
#[derive(Debug)]
pub(crate) struct Tail {
    footer: Footer,
    /// `None`: a table without entries.
    root: Option<Arc<CachedPage>>,
    range_dels: Option<Arc<FragList>>,
}

impl Tail {
    /// Checks the last two pages of a table of `pages` pages.
    pub(crate) fn of(
        [root, last]: &[PageBuf; 2],
        pages: u32,
        id: &ObjectIdentity,
        k: &'static Kernels,
    ) -> Result<Tail> {
        let footer = Footer::parse(last, pages, id, k)?;
        let f = &footer;
        let root = if f.entries > 0 {
            // The sections tile the file, so the root is the page before.
            let meta = index::check_root(f, root, id.seed(), k)?;
            Some(CachedPage::filled(Some(meta), root))
        } else {
            None
        };
        Ok(Tail {
            footer,
            root,
            range_dels: None,
        })
    }

    pub(crate) fn footer(&self) -> &Footer {
        &self.footer
    }

    /// Reads and decodes the range tombstones, if there are any.
    pub(crate) fn read_section(&mut self, file: &dyn ReadableFile, k: &Kernels) -> Result<()> {
        self.range_dels = read_section(&self.footer, file, k)?;
        Ok(())
    }

    /// At most the bytes the table with footer `footer` takes Full, besides its
    /// struct and the keys of the footer.
    pub(crate) fn full_bytes(footer: &Footer) -> u64 {
        let filter = u64::from(footer.filter_planes) * u64::from(footer.filter_pages_per_plane);
        let rd = footer.rd.as_ref().map_or(0, |rd| {
            FragList::column_bytes(rd.fragments.into(), rd.seqs.into(), rd.key_bytes)
        });
        filter * PAGE_SIZE as u64 + Index::bytes_of(footer) + Note::bytes_of(footer) + rd
    }
}

/// Pages `first..first + n` of `file`. The footer tiled the file, so `n` is
/// at most its length.
fn read_pages(file: &dyn ReadableFile, first: u32, n: u32) -> Result<Vec<PageBuf>> {
    let mut pages = vec![[0u8; PAGE_SIZE]; n as usize];
    if n > 0 {
        file.read_exact_at(
            u64::from(first) * PAGE_SIZE as u64,
            pages.as_flattened_mut(),
        )?;
    }
    Ok(pages)
}

/// The range tombstones of the table with footer `footer`.
fn read_section(
    footer: &Footer,
    file: &dyn ReadableFile,
    k: &Kernels,
) -> Result<Option<Arc<FragList>>> {
    let Some(rd) = &footer.rd else {
        return Ok(None);
    };
    let first = footer.index_first - footer.note_pages - rd.pages;
    let b = read_pages(file, first, rd.pages)?;
    let list = decode_section(footer, rd, &b, first, footer.seed(), k)?;
    Ok(Some(Arc::new(list)))
}

impl Table {
    /// Opens the table `id` of `pages` pages.
    pub fn open(file: Arc<dyn ReadableFile>, pages: u32, id: &ObjectIdentity) -> Result<Table> {
        let named = Arc::clone(&file);
        Self::open_inner(file, pages, id).map_err(|e| in_table(e, &*named, id.object_id))
    }

    fn open_inner(file: Arc<dyn ReadableFile>, pages: u32, id: &ObjectIdentity) -> Result<Table> {
        let k = gluon_simd::kernels();
        if pages == 0 || file.len() != u64::from(pages) * PAGE_SIZE as u64 {
            return Err(corrupt("the file has another length than its table"));
        }
        let mut last = [0u8; PAGE_SIZE];
        file.read_exact_at(u64::from(pages - 1) * PAGE_SIZE as u64, &mut last)?;
        let footer = Footer::parse(&last, pages, id, k)?;
        let dicts = (1..=footer.codec.dicts.len() as u16)
            .map(|slot| read_dict(&*file, &footer, slot, k))
            .collect::<Result<_>>()?;
        let mut t = Self::full(footer, file, k, None)?;
        t.dicts = dicts;
        Ok(t)
    }

    /// The table with footer `footer` in its Full form, without dictionaries.
    /// `keep`: its range tombstones, if they are here already.
    fn full(
        footer: Footer,
        file: Arc<dyn ReadableFile>,
        k: &'static Kernels,
        keep: Option<Arc<FragList>>,
    ) -> Result<Table> {
        let seed = footer.seed();
        let n = u32::from(footer.filter_planes) * footer.filter_pages_per_plane;
        let filter = read_pages(&*file, footer.filter_first, n)?;
        if footer.entries > 0 {
            check_filter(&footer, &filter, seed, k)?;
        }
        let range_dels = match keep {
            Some(l) => Some(l),
            None => read_section(&footer, &*file, k)?,
        };
        let index = if footer.entries > 0 {
            let b = read_pages(&*file, footer.index_first, footer.index_pages)?;
            Index::load(&footer, b, seed, k)?
        } else {
            Index::default()
        };
        let note = if footer.note_pages > 0 {
            let first = footer.index_first - footer.note_pages;
            let b = read_pages(&*file, first, footer.note_pages)?;
            Note::load(&footer, &b, &index, k)?
        } else {
            Note::default()
        };
        Ok(Table {
            filter,
            index,
            note,
            range_dels,
            ..Self::bare(footer, file, k)
        })
    }

    /// The table with nothing in memory but its footer.
    fn bare(footer: Footer, file: Arc<dyn ReadableFile>, k: &'static Kernels) -> Table {
        let seed = footer.seed();
        Table {
            footer,
            file,
            k,
            seed,
            filter: Vec::new(),
            index: Index::default(),
            note: Note::default(),
            dicts: Vec::new(),
            no_dict: TableDict::none(),
            range_dels: None,
            shell: None,
        }
    }

    /// The table of `tail` in its Full form, for a store: it has no
    /// dictionaries of its own. Also the bytes it read.
    pub(crate) fn full_of(
        tail: Tail,
        file: Arc<dyn ReadableFile>,
        k: &'static Kernels,
    ) -> Result<(Table, u64)> {
        let f = &tail.footer;
        let rd = f.rd.as_ref().filter(|_| tail.range_dels.is_none());
        let bytes = [
            u32::from(f.filter_planes) * f.filter_pages_per_plane,
            rd.map_or(0, |rd| rd.pages),
            f.note_pages,
            f.index_pages,
        ];
        let bytes = bytes.iter().map(|&n| u64::from(n) * PAGE_SIZE as u64).sum();
        let object_id = f.object_id;
        let named = Arc::clone(&file);
        let t = Self::full(tail.footer, file, k, tail.range_dels)
            .map_err(|e| in_table(e, &*named, object_id))?;
        Ok((t, bytes))
    }

    /// The table of `tail` as a shell. No I/O; `tail` holds its range
    /// tombstones. `wanted`: the charge it would take Full.
    pub(crate) fn shell_of(
        tail: Tail,
        file: Arc<dyn ReadableFile>,
        k: &'static Kernels,
        stats: Arc<MetaPageStats>,
        wanted: u64,
    ) -> Result<Table> {
        if tail.footer.rd.is_some() != tail.range_dels.is_some() {
            return Err(corrupt("a shell without its range tombstones"));
        }
        Ok(Table {
            range_dels: tail.range_dels,
            shell: Some(Box::new(Shell::new(tail.root, stats, wanted))),
            ..Self::bare(tail.footer, file, k)
        })
    }

    /// This shell's Full form, and the bytes it read.
    pub(crate) fn promoted(&self) -> Result<(Table, u64)> {
        if self.shell.is_none() {
            return Err(corrupt("promoting a table that is not a shell"));
        }
        let tail = Tail {
            footer: self.footer.clone(),
            root: None,
            range_dels: self.range_dels.clone(),
        };
        Self::full_of(tail, Arc::clone(&self.file), self.k)
    }

    /// This Full table as a shell. No I/O.
    pub(crate) fn demoted(&self, stats: Arc<MetaPageStats>, wanted: u64) -> Result<Table> {
        if self.shell.is_some() {
            return Err(corrupt("demoting a shell"));
        }
        let root = match self.index.root() {
            Some(b) => {
                let meta = index::check_root(&self.footer, b, self.seed, self.k)?;
                Some(CachedPage::filled(Some(meta), b))
            }
            None => None,
        };
        let tail = Tail {
            footer: self.footer.clone(),
            root,
            range_dels: self.range_dels.clone(),
        };
        Self::shell_of(tail, Arc::clone(&self.file), self.k, stats, wanted)
    }

    pub(crate) fn shell(&self) -> Option<&Shell> {
        self.shell.as_deref()
    }

    pub(crate) fn is_shell(&self) -> bool {
        self.shell.is_some()
    }

    /// The dictionary of slot `slot` (from 1), read from the file.
    pub(crate) fn load_dict(&self, slot: u16) -> Result<TableDict> {
        read_dict(&*self.file, &self.footer, slot, self.k)
    }

    /// The last key of each part of the table that the root page of its index names:
    /// of the frames if the index is one page, else of the pages below.
    pub(crate) fn root_keys(&self) -> Result<Vec<Vec<u8>>> {
        let f = &self.footer;
        if f.entries == 0 {
            return Ok(Vec::new());
        }
        let lost = || corrupt("the root of its index is not in memory");
        let shell = self.shell.as_ref().and_then(|s| s.root());
        let page = match shell {
            Some(p) => p.bytes(),
            None => self.index.root().ok_or_else(lost)?,
        };
        let meta = index::check_root(f, page, self.seed, self.k)?;
        let v = IndexPageView::attach(page, self.k, meta);
        let key = |i| {
            let mut key = Vec::new();
            v.key_into(i, &mut key);
            key
        };
        Ok((0..v.len()).map(key).collect())
    }

    /// The table's file.
    pub(crate) fn file(&self) -> &dyn ReadableFile {
        &*self.file
    }

    /// What unpacks a block without a dictionary.
    pub(crate) fn no_dict(&self) -> &TableDict {
        &self.no_dict
    }

    /// The table's footer.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// The table's range tombstones.
    pub fn range_dels(&self) -> Option<&Arc<FragList>> {
        self.range_dels.as_ref()
    }

    /// Bytes the open table holds.
    pub fn resident_bytes(&self) -> usize {
        size_of::<Table>()
            + self.filter.capacity() * PAGE_SIZE
            + self.index.memory_bytes()
            + self.note.memory_bytes()
            + self.shell.as_ref().map_or(0, |s| {
                let root = s.root().filter(|_| !planted(Canary::ShellChargeOmitsRoot));
                size_of::<Shell>() + root.map_or(0, |_| crate::cache::PAGE_CHARGE as usize)
            })
            + self.dicts.iter().map(|d| d.as_bytes().len()).sum::<usize>()
            + self.footer.smallest.capacity()
            + self.footer.largest.capacity()
            + self
                .range_dels
                .as_ref()
                .map_or(0, |l| l.memory_bytes() as usize)
    }
}
