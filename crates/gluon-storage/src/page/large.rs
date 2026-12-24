//! The large region of a table being built, as a list of extents that `finish`
//! writes in order.
//!
//! An extent is one of:
//!
//! - **Owned:** the value's bytes, laid out in pages and held in pieces of
//!   at most [`PIECE_PAGES`] pages (a repair);
//! - **Left** where it is ([`LargeSource`]), and copied by
//!   [`LargeRegion::write`] one piece at a time through one buffer:
//!   - in an input table of a compaction ([`LargeInput`]): nothing of the
//!     value is read before, and it is checked as it is read;
//!   - in the memtable of a flush ([`MemLarge`]): the value was hashed in
//!     place, and is looked up again for each piece.
//!
//! All give the same bytes: an extent's segments, their hashes and the
//! reference's `check` do not depend on the table that holds them; only a
//! directory page's trailer does, and it is sealed as it is written.

use std::sync::Arc;

use gluon_simd::Kernels;
use gluon_sys::AlignedBuf;

use crate::coding::{SEED_FILE, xxh3, xxh3_parts};
use crate::error::{Error, Result};
use crate::fs::{BlockBuf, ReadableFile};
use crate::memtable::MemValue;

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

/// A large value where a table holds it, unread: what its reference says, and
/// the table's file. A compaction copies it from there into its output; a
/// reader reads it when its bytes are asked for ([`LargeInput::read_into`]).
///
/// It holds the file as `Table2` reads it, not the table, so the table
/// cache can still evict the table's metadata. In a store that file opens
/// within `max_open_files`, for one read at a time (`table_cache.rs`,
/// `FileSlot`): holding it takes no descriptor.
#[derive(Debug, Clone)]
pub(crate) struct LargeInput {
    file: Arc<dyn ReadableFile>,
    /// The table's number and object seed.
    object_id: u64,
    seed: u64,
    /// The extent's first page, a logical page of the table.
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

    /// The memory [`LargeInput::read_into`] fills: the extent's pages.
    pub(crate) fn read_bytes(&self) -> usize {
        let shape = Shape::of(self.len());
        (shape.dir_pages + shape.data_pages) * PAGE_SIZE
    }

    /// Reads the value into `out` (replacing it), in one read, and checks it
    /// there. Every check of [`super::check_large`] runs on every byte before
    /// this returns; on any error `out` is empty.
    ///
    /// The directory goes to a small buffer of its own and the segments
    /// straight to `out`'s memory (what the file system can do; see
    /// [`ReadableFile::read_split`]), so the value is neither zeroed first
    /// nor copied.
    pub(crate) fn read_into(&self, out: &mut Vec<u8>) -> Result<()> {
        let r = self.read_checked(out);
        if r.is_err() {
            out.clear();
        }
        r
    }

    fn read_checked(&self, out: &mut Vec<u8>) -> Result<()> {
        let r = self.local();
        let base = u64::from(self.first);
        let shape = Shape::of(self.len());
        let mut head = AlignedBuf::zeroed(shape.dir_pages * PAGE_SIZE, PAGE_SIZE)?;
        self.file.read_split(
            base * PAGE_SIZE as u64,
            &mut head,
            out,
            shape.data_pages * PAGE_SIZE,
        )?;
        let mut dir = Vec::with_capacity(shape.segments);
        for (d, b) in head.as_chunks::<PAGE_SIZE>().0.iter().enumerate() {
            check_large_dir_page(&r, self.object_id, self.seed, base, d, b, &mut dir)
                .map_err(|f| f.error)?;
        }
        check_large_directory(&r, base, &dir).map_err(|f| f.error)?;
        // One entry for each segment, and every segment there: the pairs below
        // then cover every byte.
        if dir.len() != shape.segments || out.len() != shape.data_pages * PAGE_SIZE {
            return Err(Error::corruption("large value: not read whole"));
        }
        for (j, (&want, padded)) in dir.iter().zip(out.chunks(SEGMENT_SIZE)).enumerate() {
            let no = base + (shape.dir_pages + j * SEGMENT_PAGES) as u64;
            check_large_segment(&r, no, j, want, padded).map_err(|f| f.error)?;
        }
        out.truncate(self.len());
        Ok(())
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

/// A large value left in the memtable a flush writes: where it is, and its
/// directory. Cheap to clone.
#[derive(Debug, Clone)]
pub(crate) struct MemLarge(Arc<MemLargeBody>);

#[derive(Debug)]
struct MemLargeBody {
    value: MemValue,
    /// The segments' hashes, 8 bytes each, as the directory holds them.
    dir: Vec<u8>,
    check: u64,
}

impl MemLarge {
    /// Hashes `value` (a large one) where it is, at most 1 MiB under one
    /// epoch guard.
    pub(crate) fn new(value: MemValue, k: &Kernels) -> Result<MemLarge> {
        let segments = Shape::of(value.len()).segments;
        let mut dir = Vec::with_capacity(8 * segments);
        for j0 in (0..segments).step_by(PIECE_SEGMENTS) {
            value.read(|v| {
                for seg in v.chunks(SEGMENT_SIZE).skip(j0).take(PIECE_SEGMENTS) {
                    dir.extend_from_slice(&padded_hash(seg, k).to_le_bytes());
                }
            })?;
        }
        let check = xxh3(&dir, SEED_FILE);
        Ok(MemLarge(Arc::new(MemLargeBody { value, dir, check })))
    }

    /// Lays the extent out in `buf` piece by piece, each copied under its
    /// own epoch guard, and hands each on with no guard held.
    fn copy(
        &self,
        to: &Target<'_>,
        rel: u32,
        buf: &mut Vec<PageBuf>,
        sink: &mut dyn FnMut(&[PageBuf]) -> Result<()>,
    ) -> Result<()> {
        let MemLargeBody { value, dir, .. } = &*self.0;
        let shape = Shape::of(value.len());
        let mut j0 = 0;
        while j0 < shape.segments {
            let j1 = shape.piece_end(j0);
            buf.clear();
            value.read(|v| shape.lay_out(v, j0, j1, buf))?;
            if j0 == 0 {
                put_directory(buf, dir);
                for (d, b) in buf.iter_mut().take(shape.dir_pages).enumerate() {
                    to.seal_dir(b, rel + d as u32);
                }
            }
            sink(buf)?;
            j0 = j1;
        }
        Ok(())
    }
}

/// The hash of a segment of a value, zero-padded to whole pages.
fn padded_hash(seg: &[u8], k: &Kernels) -> u64 {
    const ZEROS: PageBuf = [0u8; PAGE_SIZE];
    match seg.as_chunks::<PAGE_SIZE>() {
        ([one], []) => k.xxh3_4096(one, SEED_FILE),
        ([], tail) => {
            let mut page = ZEROS;
            page[..tail.len()].copy_from_slice(tail);
            k.xxh3_4096(&page, SEED_FILE)
        }
        (_, []) => xxh3(seg, SEED_FILE),
        (_, tail) => xxh3_parts(&[seg, &ZEROS[tail.len()..]], SEED_FILE),
    }
}

/// Puts the segments' hashes `dir` into the directory pages, which lead
/// `pages`.
fn put_directory(pages: &mut [PageBuf], dir: &[u8]) {
    let hashes = dir.as_chunks::<8>().0;
    for (b, hs) in pages.iter_mut().zip(hashes.chunks(DIR_ENTRIES)) {
        for (i, h) in hs.iter().enumerate() {
            wr64(b, 8 * i, u64::from_le_bytes(*h));
        }
    }
}

/// A large value left where it is until the table is finished.
#[derive(Debug, Clone)]
pub(crate) enum LargeSource {
    Input(LargeInput),
    Memtable(MemLarge),
}

impl LargeSource {
    /// The value's length.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            LargeSource::Input(v) => v.len(),
            LargeSource::Memtable(v) => v.0.value.len(),
        }
    }

    /// The reference's `check`.
    pub(super) fn check(&self) -> u64 {
        match self {
            LargeSource::Input(v) => v.check(),
            LargeSource::Memtable(v) => v.0.check,
        }
    }

    /// Bytes held besides the struct.
    pub(crate) fn held(&self) -> usize {
        match self {
            LargeSource::Input(_) => INPUT_HELD,
            LargeSource::Memtable(v) => {
                size_of::<MemLargeBody>() + v.0.dir.capacity() + v.0.value.held()
            }
        }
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

    /// Appends to `to` the pages of segments `j0..j1` of `value` (of this
    /// shape's length), zero-padded; from segment 0, after the directory
    /// pages, left zero.
    fn lay_out(&self, value: &[u8], j0: usize, j1: usize, to: &mut Vec<PageBuf>) {
        if j0 == 0 {
            to.resize(to.len() + self.dir_pages, [0u8; PAGE_SIZE]);
        }
        let bytes = &value[j0 * SEGMENT_SIZE..(j1 * SEGMENT_SIZE).min(value.len())];
        let (whole, tail) = bytes.as_chunks::<PAGE_SIZE>();
        to.extend_from_slice(whole);
        if !tail.is_empty() {
            let mut last = [0u8; PAGE_SIZE];
            last[..tail.len()].copy_from_slice(tail);
            to.push(last);
        }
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
    Left(LargeSource),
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
    pub(crate) fn memory_bytes(&self) -> usize {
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
            shape.lay_out(value, j0, j1, &mut p);
            let data = if j0 == 0 { shape.dir_pages } else { 0 };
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
            put_directory(first, &entries);
        }
        self.held += pieces.capacity() * size_of::<Vec<PageBuf>>();
        self.pages += shape.dir_pages + shape.data_pages;
        self.extents.push(Extent::Owned {
            pieces,
            dir_pages: shape.dir_pages,
        });
        xxh3(&entries, SEED_FILE)
    }

    /// Adds a value as the region's next extent, left where it is.
    pub(super) fn push_left(&mut self, v: &LargeSource) {
        let shape = Shape::of(v.len());
        self.pages += shape.dir_pages + shape.data_pages;
        self.held += v.held();
        self.extents.push(Extent::Left(v.clone()));
    }

    /// The bytes [`LargeRegion::write`] allocates: its copy buffer, at most
    /// 1 MiB; 0 with no extent left elsewhere. (A table's extents are all
    /// in input tables or all in one memtable; one with both would take a
    /// buffer for each.)
    pub(crate) fn copy_buffer_bytes(&self) -> usize {
        let (input, mem) = self.copy_pages();
        (input + mem) * PAGE_SIZE
    }

    /// The longest piece copied out of an input table, and out of a
    /// memtable, in pages.
    fn copy_pages(&self) -> (usize, usize) {
        let (mut input, mut mem) = (0, 0);
        for e in &self.extents {
            match e {
                Extent::Owned { .. } => {}
                Extent::Left(v @ LargeSource::Input(_)) => {
                    input = input.max(Shape::of(v.len()).longest_piece());
                }
                Extent::Left(v @ LargeSource::Memtable(_)) => {
                    mem = mem.max(Shape::of(v.len()).longest_piece());
                }
            }
        }
        (input, mem)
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
        let (input_pages, mem_pages) = self.copy_pages();
        let mut pages: Vec<PageBuf> = Vec::with_capacity(mem_pages);
        let mut spare = match input_pages * PAGE_SIZE {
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
                Extent::Left(v) => {
                    match &v {
                        LargeSource::Input(v) => v.copy(&to, rel, &mut spare, sink)?,
                        LargeSource::Memtable(v) => v.copy(&to, rel, &mut pages, sink)?,
                    }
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
    use crate::key::Kind;
    use crate::memtable::Memtable;
    use crate::page::LARGE_VALUE_MAX;

    /// A value left in a memtable gives the check and the bytes it gives
    /// when it is owned (the oracle: hashed over its padded pages), at the
    /// edges of a page, a segment, a piece and a directory page.
    #[test]
    fn a_memtable_extent_has_the_bytes_of_an_owned_one() {
        const S: usize = SEGMENT_SIZE;
        let k = gluon_simd::kernels();
        let lens = [
            S + 1,
            S + PAGE_SIZE,
            S + PAGE_SIZE + 1,
            2 * S - 1,
            15 * S,
            15 * S + 1,
            31 * S + 5000,
            DIR_ENTRIES * S + 1,
        ];
        let mem = Memtable::new();
        let mut owned = LargeRegion::default();
        for (seq, len) in (1..).zip(lens) {
            let v: Vec<u8> = (0..len).map(|i| (i * 31 + i / 251 + seq) as u8).collect();
            mem.insert(b"k", seq as u64, Kind::Value, &v);
        }
        let mut left = LargeRegion::default();
        let mut it = mem.flush_range();
        while it.advance() {
            let v = MemLarge::new(it.left_value().expect("a large value"), k).unwrap();
            let v = LargeSource::Memtable(v);
            let (_, _, bytes) = mem.get(b"k", it.seq()).expect("present");
            assert_eq!(v.check(), owned.push_owned(&bytes, k), "{} B", v.len());
            left.push_left(&v);
        }
        assert_eq!(left.pages(), owned.pages());
        assert!(left.memory_bytes() < 64 << 10, "{} B", left.memory_bytes());
        assert_eq!(left.copy_buffer_bytes(), PIECE_PAGES * PAGE_SIZE);
        let bytes = |r: LargeRegion| {
            let mut out: Vec<PageBuf> = Vec::new();
            r.write(77, 5, 9, k, &mut |p| {
                assert!(p.len() <= PIECE_PAGES);
                out.extend_from_slice(p);
                Ok(())
            })
            .unwrap();
            out
        };
        assert!(bytes(left) == bytes(owned), "the regions differ");
    }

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
