//! Slice MEM-2: the large region of a table being built (design 04 §1.5),
//! as a list of extents that `finish` writes in order.
//!
//! An extent is one of:
//!
//! - **Owned:** the value's bytes, laid out in pages and held in pieces of
//!   at most [`PIECE_PAGES`] pages (a flush, a repair);
//! - **Input:** a reference to the same extent in an input table of a
//!   compaction ([`LargeInput`]). Nothing of the value is read before
//!   [`LargeRegion::write`], which reads it, checks it and writes it one
//!   piece at a time through one buffer.
//!
//! Both give the same bytes: an extent's segments, their hashes and the
//! reference's `check` do not depend on the table that holds them; only a
//! directory page's trailer does, and it is sealed as it is written.

use std::sync::Arc;

use gluon_simd::Kernels;
use gluon_sys::AlignedBuf;

use crate::coding::{SEED_FILE, xxh3};
use crate::error::{Error, Result};
use crate::fs::{BlockBuf, ReadableFile};

use super::layout::{seal, wr64};
use super::parse::{check_large_dir_page, check_large_directory, check_large_segment};
use super::{DIR_ENTRIES, LargeRef, PAGE_SIZE, PAGE_TYPE_LARGE_DIR, PageBuf, SEGMENT_SIZE};

/// Pages of a whole segment.
const SEGMENT_PAGES: usize = SEGMENT_SIZE / PAGE_SIZE;
/// The most pages of an extent held, read or written at once: 1 MiB.
const PIECE_PAGES: usize = 256;
/// Whole segments of a piece. The first piece holds one fewer, since it
/// starts with the directory pages (at most 3).
const PIECE_SEGMENTS: usize = PIECE_PAGES / SEGMENT_PAGES;
/// What an input extent keeps alive besides itself, an estimate: its
/// table's file slot, once the table cache let the table go.
const INPUT_HELD: usize = 256;

const _: () = assert!(
    super::LARGE_VALUE_MAX
        .div_ceil(SEGMENT_SIZE)
        .div_ceil(DIR_ENTRIES)
        <= SEGMENT_PAGES
);

/// A large value where a compaction's input table holds it: what its
/// reference says, and the table's file.
///
/// It holds the file as `Table2` reads it, not the table, so the table
/// cache can still evict the table's metadata. In a store that file opens
/// within `max_open_files`, for one read at a time (`table_cache.rs`,
/// `FileSlot`): holding it takes no descriptor.
#[derive(Debug, Clone)]
pub(crate) struct LargeInput {
    file: Arc<dyn ReadableFile>,
    /// The input table's number and object seed.
    object_id: u64,
    seed: u64,
    /// The extent's first page, a logical page of the input table.
    first: u32,
    len: u32,
    check: u64,
}

impl LargeInput {
    /// The extent `r` of table `object_id`, starting at its logical page
    /// `first`. The caller checked `r`'s bounds.
    pub(crate) fn new(
        file: Arc<dyn ReadableFile>,
        object_id: u64,
        seed: u64,
        first: u32,
        r: &LargeRef,
    ) -> LargeInput {
        LargeInput {
            file,
            object_id,
            seed,
            first,
            len: r.len,
            check: r.check,
        }
    }

    /// The value's length.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    /// The reference's `check`, which holds in every table.
    pub(super) fn check(&self) -> u64 {
        self.check
    }

    /// The reference, of an extent that starts at the region's page 0.
    fn local(&self) -> LargeRef {
        LargeRef {
            first_page: 0,
            len: self.len,
            check: self.check,
        }
    }

    /// Reads, checks and hands on the extent, piece by piece. Every check
    /// of [`super::check_large`] runs, each on a piece before that piece is
    /// handed on.
    fn copy(
        &self,
        to: &Target<'_>,
        rel: u32,
        spare: &mut Option<BlockBuf>,
        sink: &mut dyn FnMut(&[PageBuf]) -> Result<()>,
    ) -> std::result::Result<(), BuildError> {
        let input = |error: Error| BuildError {
            error,
            input: Some(self.object_id),
        };
        let r = self.local();
        let base = u64::from(self.first);
        let shape = Shape::of(self.len());
        let mut dir = Vec::with_capacity(shape.segments);
        let mut j0 = 0;
        while j0 < shape.segments {
            let j1 = shape.piece_end(j0);
            let (lo, hi) = shape.pages(j0, j1);
            let mut buf = self
                .file
                .read_block(
                    (base + lo as u64) * PAGE_SIZE as u64,
                    (hi - lo) * PAGE_SIZE,
                    spare.take(),
                )
                .map_err(|e| input(e.into()))?;
            let (pages, _) = buf.as_chunks_mut::<PAGE_SIZE>();
            let dirs = if j0 == 0 { shape.dir_pages } else { 0 };
            for (d, b) in pages.iter_mut().take(dirs).enumerate() {
                check_large_dir_page(&r, self.object_id, self.seed, base, d, b, &mut dir)
                    .map_err(|f| input(f.error))?;
                to.seal_dir(b, rel + d as u32);
            }
            if j0 == 0 {
                check_large_directory(&r, base, &dir).map_err(|f| input(f.error))?;
            }
            let data = pages.get(dirs..).unwrap_or_default();
            for (j, padded) in (j0..j1).zip(data.chunks(SEGMENT_PAGES)) {
                let want = dir
                    .get(j)
                    .copied()
                    .ok_or_else(|| input(Error::corruption("large directory: too short")))?;
                let no = base + shape.pages(j, j + 1).0 as u64;
                check_large_segment(&r, no, j, want, padded.as_flattened())
                    .map_err(|f| input(f.error))?;
            }
            // An error from here on is the output's.
            sink(pages)?;
            *spare = Some(buf);
            j0 = j1;
        }
        Ok(())
    }
}

/// Why a table could not be finished: `input` is the number of the input
/// table when reading or checking one of its large values failed; `None`
/// for every other error, one of the output's own file included.
#[derive(Debug)]
pub(crate) struct BuildError {
    pub error: Error,
    pub input: Option<u64>,
}

impl From<Error> for BuildError {
    fn from(error: Error) -> Self {
        BuildError { error, input: None }
    }
}

/// How the pages of one extent split into segments and pieces.
struct Shape {
    segments: usize,
    dir_pages: usize,
    data_pages: usize,
}

impl Shape {
    fn of(len: usize) -> Shape {
        let segments = len.div_ceil(SEGMENT_SIZE);
        Shape {
            segments,
            dir_pages: segments.div_ceil(DIR_ENTRIES),
            data_pages: len.div_ceil(PAGE_SIZE),
        }
    }

    /// The segment that ends the piece starting at segment `j0`.
    fn piece_end(&self, j0: usize) -> usize {
        let n = PIECE_SEGMENTS - usize::from(j0 == 0);
        (j0 + n).min(self.segments)
    }

    /// The extent's pages that hold segments `j0..j1`; from segment 0, the
    /// directory pages too.
    fn pages(&self, j0: usize, j1: usize) -> (usize, usize) {
        let lo = if j0 == 0 {
            0
        } else {
            self.dir_pages + j0 * SEGMENT_PAGES
        };
        let hi = self.dir_pages + (j1 * SEGMENT_PAGES).min(self.data_pages);
        (lo, hi)
    }

    /// The longest piece, in pages.
    fn longest_piece(&self) -> usize {
        let mut most = 0;
        let mut j0 = 0;
        // The second piece is the longest there can be.
        while j0 < self.segments && j0 < PIECE_SEGMENTS {
            let j1 = self.piece_end(j0);
            let (lo, hi) = self.pages(j0, j1);
            most = most.max(hi - lo);
            j0 = j1;
        }
        most
    }
}

/// The table being written, as its directory pages name it.
struct Target<'k> {
    /// The large region's first logical page.
    first: u32,
    object_id: u64,
    seed: u64,
    kernels: &'k Kernels,
}

impl Target<'_> {
    /// Seals the directory page at page `rel` of the region.
    fn seal_dir(&self, b: &mut PageBuf, rel: u32) {
        // The builder keeps the table below 2^32 pages.
        let no = self.first + rel;
        seal(
            b,
            self.object_id,
            no,
            PAGE_TYPE_LARGE_DIR,
            self.seed,
            self.kernels,
        );
    }
}

#[derive(Debug)]
enum Extent {
    /// The extent's pages, its directory pages not sealed yet.
    Owned {
        pieces: Vec<Vec<PageBuf>>,
        dir_pages: usize,
    },
    Input(LargeInput),
}

/// The large region so far (module docs).
#[derive(Debug, Default)]
pub(crate) struct LargeRegion {
    extents: Vec<Extent>,
    pages: usize,
    /// Bytes the extents hold besides their entry in `extents`.
    held: usize,
}

impl LargeRegion {
    /// The region's pages.
    pub(super) fn pages(&self) -> usize {
        self.pages
    }

    /// Bytes held, by capacity.
    pub(super) fn memory_bytes(&self) -> usize {
        self.held + self.extents.capacity() * size_of::<Extent>()
    }

    /// Copies in `value` (a large one) as the region's next extent: its
    /// directory pages, then each 64 KiB segment zero-padded to whole
    /// pages. Returns the reference's `check`.
    pub(super) fn push_owned(&mut self, value: &[u8], k: &Kernels) -> u64 {
        let shape = Shape::of(value.len());
        let mut entries = Vec::with_capacity(8 * shape.segments);
        let mut pieces = Vec::with_capacity(shape.segments / PIECE_SEGMENTS + 1);
        let mut j0 = 0;
        while j0 < shape.segments {
            let j1 = shape.piece_end(j0);
            let (lo, hi) = shape.pages(j0, j1);
            let mut p: Vec<PageBuf> = Vec::with_capacity(hi - lo);
            if j0 == 0 {
                p.resize(shape.dir_pages, [0u8; PAGE_SIZE]);
            }
            let data = p.len();
            let bytes = &value[j0 * SEGMENT_SIZE..(j1 * SEGMENT_SIZE).min(value.len())];
            let (whole, tail) = bytes.as_chunks::<PAGE_SIZE>();
            p.extend_from_slice(whole);
            if !tail.is_empty() {
                let mut last = [0u8; PAGE_SIZE];
                last[..tail.len()].copy_from_slice(tail);
                p.push(last);
            }
            for seg in p[data..].chunks(SEGMENT_PAGES) {
                // A segment of one page is K1's 4,096-byte shape; a longer
                // one is one XXH3 over the padded segment.
                let h = match seg {
                    [one] => k.xxh3_4096(one, SEED_FILE),
                    many => xxh3(many.as_flattened(), SEED_FILE),
                };
                entries.extend_from_slice(&h.to_le_bytes());
            }
            self.held += p.capacity() * PAGE_SIZE;
            pieces.push(p);
            j0 = j1;
        }
        // The directory pages lead the first piece.
        if let Some(first) = pieces.first_mut() {
            let hashes = entries.as_chunks::<8>().0;
            for (b, hs) in first.iter_mut().zip(hashes.chunks(DIR_ENTRIES)) {
                for (i, h) in hs.iter().enumerate() {
                    wr64(b, 8 * i, u64::from_le_bytes(*h));
                }
            }
        }
        self.held += pieces.capacity() * size_of::<Vec<PageBuf>>();
        self.pages += shape.dir_pages + shape.data_pages;
        self.extents.push(Extent::Owned {
            pieces,
            dir_pages: shape.dir_pages,
        });
        xxh3(&entries, SEED_FILE)
    }

    /// Adds the input's extent as the region's next one, unread.
    pub(super) fn push_input(&mut self, v: &LargeInput) {
        let shape = Shape::of(v.len());
        self.pages += shape.dir_pages + shape.data_pages;
        self.held += INPUT_HELD;
        self.extents.push(Extent::Input(v.clone()));
    }

    /// The bytes [`LargeRegion::write`] allocates: its read buffer, at most
    /// 1 MiB; 0 with no input extent.
    pub(crate) fn copy_buffer_bytes(&self) -> usize {
        let pages = self.extents.iter().map(|e| match e {
            Extent::Owned { .. } => 0,
            Extent::Input(v) => Shape::of(v.len()).longest_piece(),
        });
        pages.max().unwrap_or(0) * PAGE_SIZE
    }

    /// Hands the region to `sink` in order, in runs of at most 1 MiB; its
    /// first page is logical page `first` of the table `(object_id, seed)`.
    /// Each owned piece is let go once written.
    pub(crate) fn write(
        self,
        first: u32,
        object_id: u64,
        seed: u64,
        kernels: &Kernels,
        sink: &mut dyn FnMut(&[PageBuf]) -> Result<()>,
    ) -> std::result::Result<(), BuildError> {
        let to = Target {
            first,
            object_id,
            seed,
            kernels,
        };
        let mut spare = match self.copy_buffer_bytes() {
            0 => None,
            n => {
                let buf = AlignedBuf::zeroed(n, PAGE_SIZE).map_err(Error::from)?;
                Some(BlockBuf::new(buf, 0, n).map_err(Error::from)?)
            }
        };
        let mut rel = 0u32;
        for e in self.extents {
            match e {
                Extent::Owned {
                    mut pieces,
                    dir_pages,
                } => {
                    if let Some(p) = pieces.first_mut() {
                        for (d, b) in p.iter_mut().take(dir_pages).enumerate() {
                            to.seal_dir(b, rel + d as u32);
                        }
                    }
                    for p in pieces {
                        sink(&p)?;
                        rel += p.len() as u32;
                    }
                }
                Extent::Input(v) => {
                    v.copy(&to, rel, &mut spare, sink)?;
                    let shape = Shape::of(v.len());
                    rel += (shape.dir_pages + shape.data_pages) as u32;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::LARGE_VALUE_MAX;

    /// The pieces of an extent tile it, hold at most 1 MiB each and never
    /// split a segment; `longest_piece` is their longest.
    #[test]
    fn pieces_tile_the_extent_within_a_mebibyte() {
        const S: usize = SEGMENT_SIZE;
        for len in [
            S + 1,
            15 * S,
            15 * S + 1,
            31 * S,
            31 * S + 1,
            DIR_ENTRIES * S,
            DIR_ENTRIES * S + 1,
            LARGE_VALUE_MAX - 1,
            LARGE_VALUE_MAX,
        ] {
            let s = Shape::of(len);
            let (mut j0, mut at, mut most) = (0, 0, 0);
            while j0 < s.segments {
                let j1 = s.piece_end(j0);
                let (lo, hi) = s.pages(j0, j1);
                assert_eq!(lo, at, "{len} B: segment {j0}");
                assert!(j1 > j0 && hi - lo <= PIECE_PAGES, "{len} B: segment {j0}");
                most = most.max(hi - lo);
                (j0, at) = (j1, hi);
            }
            assert_eq!(at, s.dir_pages + s.data_pages, "{len} B");
            assert_eq!(s.longest_piece(), most, "{len} B");
        }
    }
}
