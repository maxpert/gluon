//! Table files `{n:016x}.gtb`: m0-plan §P3, background in design §6.7.
//!
//! Layout: `[data blocks][filter block][index block][footer 64 B]`, each
//! block followed by a 16-byte trailer:
//!
//! ```text
//! TRAILER  0x00 u8 block_type (1 data, 2 index, 3 filter)  0x01 u8 codec = 0
//!          0x02 u16 0  0x04 u32 payload_len
//!          0x08 u64 XXH3-64(payload ‖ trailer[0..8], SEED_FILE)
//! INDEX    payload = { varint key_len, key, u64 seq, u64 offset, u32 len }*
//!          one per data block, in order: the block's last internal key and
//!          its handle; `len` counts the payload only
//! FOOTER   0x00 "GLUONTBL"  0x08 u32 version = 1  0x0C u32 flags = 0
//!          0x10 u64 filter_off  0x18 u64 filter_len  0x20 u64 index_off
//!          0x28 u64 index_len  0x30 u64 file number
//!          0x38 u64 XXH3-64(footer[0..0x38], SEED_FILE)
//! ```
//!
//! `filter_len` and `index_len` count the payload only; the trailer follows
//! at `off + len` (maintainer decision 4). Blocks are contiguous and `open`
//! checks that they tile the file exactly.

use std::cmp::Ordering;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_simd::Kernels;
use gluon_sys::AlignedBuf;

use crate::block::{
    BLOCK_MAX_ENTRIES, BlockBuilder, BlockLayout, BlockReader, DEFAULT_BLOCK_BYTES, Entry,
};
use crate::cache::BlockCache;
use crate::coding::{Reader, SEED_FILE, get_u32, get_u64, put_varint, xxh3, xxh3_parts};
use crate::error::{Error, Result};
use crate::fence::{FenceIndex, FenceKeys};
use crate::filter::{DEFAULT_MILLIBITS_PER_KEY, FilterReader, build_filter};
use crate::fs::{BlockBuf, Fs, ReadableFile, WritableFile};
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq, cmp_internal, key_hash};

const MAGIC: &[u8; 8] = b"GLUONTBL";
const VERSION: u32 = 1;
const FOOTER_LEN: usize = 64;
const TRAILER_LEN: usize = 16;

const BLOCK_DATA: u8 = 1;
const BLOCK_INDEX: u8 = 2;
const BLOCK_FILTER: u8 = 3;

/// Largest `block_bytes` a builder accepts. Keeps every block (target plus
/// one oversized entry) well inside the `u32` offsets of `GB1`.
pub(crate) const MAX_BLOCK_BYTES: usize = 1 << 30;

/// Path of table `number` in `dir`: `{number:016x}.gtb`.
pub fn table_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("{number:016x}.gtb"))
}

/// Builder options that change a table's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableOptions {
    /// Target data block size in bytes.
    pub block_bytes: usize,
    /// Filter density in thousandths of a bit per distinct user key.
    pub filter_millibits_per_key: u32,
}

impl Default for TableOptions {
    fn default() -> Self {
        TableOptions {
            block_bytes: DEFAULT_BLOCK_BYTES,
            filter_millibits_per_key: DEFAULT_MILLIBITS_PER_KEY,
        }
    }
}

/// What the manifest records about a finished table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableMeta {
    pub number: u64,
    pub size: u64,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub entries: u64,
}

/// The 16-byte trailer for `payload`.
fn trailer(block_type: u8, payload: &[u8]) -> Result<[u8; TRAILER_LEN]> {
    let len = u32::try_from(payload.len())
        .map_err(|_| Error::InvalidArgument("table block larger than 4 GiB".into()))?;
    let mut t = [0u8; TRAILER_LEN];
    t[0] = block_type;
    t[4..8].copy_from_slice(&len.to_le_bytes());
    let sum = xxh3_parts(&[payload, &t[..8]], SEED_FILE);
    t[8..16].copy_from_slice(&sum.to_le_bytes());
    Ok(t)
}

/// Checks the trailer at the end of `framed` (payload then trailer) and
/// returns the payload length.
fn check_trailer(framed: &[u8], block_type: u8) -> Result<usize> {
    let plen = framed
        .len()
        .checked_sub(TRAILER_LEN)
        .ok_or_else(|| Error::corruption("table block shorter than its trailer"))?;
    let (payload, t) = framed.split_at(plen);
    if t[0] != block_type || t[1] != 0 || t[2] != 0 || t[3] != 0 {
        return Err(Error::corruption(format!(
            "table block trailer: type {} codec {}, expected type {block_type} codec 0",
            t[0], t[1]
        )));
    }
    if get_u32(t, 4) as usize != plen {
        return Err(Error::corruption("table block trailer: length mismatch"));
    }
    if get_u64(t, 8) != xxh3_parts(&[payload, &t[..8]], SEED_FILE) {
        return Err(Error::corruption("table block checksum mismatch"));
    }
    Ok(plen)
}

/// Writes one table file from entries added in internal order.
///
/// Block cut (maintainer decision 3): an entry joins the current block if
/// the block is empty, or if the block's exact encoded length with the entry
/// is at most `block_bytes` and the block holds fewer than 256 entries.
#[derive(Debug)]
pub struct TableBuilder {
    file: Box<dyn WritableFile>,
    number: u64,
    opts: TableOptions,
    block: BlockBuilder,
    /// Reused encode buffer for data blocks.
    scratch: Vec<u8>,
    /// Bytes written so far.
    offset: u64,
    /// Index payload, built as blocks are cut.
    index: Vec<u8>,
    /// `key_hash` of each distinct user key, for the filter.
    hashes: Vec<u64>,
    last_key: Vec<u8>,
    last_seq: Seq,
    last_hash: u64,
    smallest: Vec<u8>,
    min_seq: Seq,
    max_seq: Seq,
    entries: u64,
    /// A write failed; the file is unusable.
    failed: bool,
}

impl TableBuilder {
    /// Creates the file at `path`.
    pub fn new(fs: &Arc<dyn Fs>, path: &Path, number: u64, opts: TableOptions) -> Result<Self> {
        if opts.block_bytes > MAX_BLOCK_BYTES {
            return Err(Error::InvalidArgument(format!(
                "block_bytes {} above {MAX_BLOCK_BYTES}",
                opts.block_bytes
            )));
        }
        let file = fs.create(path)?;
        Ok(TableBuilder {
            file,
            number,
            opts,
            block: BlockBuilder::new(),
            scratch: Vec::new(),
            offset: 0,
            index: Vec::new(),
            hashes: Vec::new(),
            last_key: Vec::new(),
            last_seq: 0,
            last_hash: 0,
            smallest: Vec::new(),
            min_seq: 0,
            max_seq: 0,
            entries: 0,
            failed: false,
        })
    }

    /// Appends an entry. Entries must arrive in internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        if key.len() > MAX_KEY_LEN || value.len() > MAX_VALUE_LEN || seq > MAX_SEQ {
            return Err(Error::InvalidArgument(format!(
                "table entry out of limits: key {} B, value {} B, seq {seq}",
                key.len(),
                value.len()
            )));
        }
        let same = self.entries > 0 && key == self.last_key.as_slice();
        if self.entries > 0
            && cmp_internal(&self.last_key, self.last_seq, key, seq) != Ordering::Less
        {
            return Err(Error::InvalidArgument(
                "table entries not in internal order".into(),
            ));
        }
        let hash = if same { self.last_hash } else { key_hash(key) };
        if !self.block.is_empty()
            && (self.block.len() >= BLOCK_MAX_ENTRIES
                || self.block.size_with(key, seq, value.len()) > self.opts.block_bytes)
        {
            self.flush_block()?;
        }
        self.block.add_hashed(key, hash, seq, kind, value);

        if !same {
            self.hashes.push(hash);
            self.last_key.clear();
            self.last_key.extend_from_slice(key);
        }
        if self.entries == 0 {
            self.smallest = key.to_vec();
            self.min_seq = seq;
            self.max_seq = seq;
        } else {
            self.min_seq = self.min_seq.min(seq);
            self.max_seq = self.max_seq.max(seq);
        }
        self.last_hash = hash;
        self.last_seq = seq;
        self.entries += 1;
        Ok(())
    }

    /// Appends `payload` and its trailer; returns the payload's offset.
    fn write_block(&mut self, block_type: u8, payload: &[u8]) -> Result<u64> {
        let t = trailer(block_type, payload)?;
        let r = self
            .file
            .append(payload)
            .and_then(|()| self.file.append(&t));
        if let Err(e) = r {
            self.failed = true;
            return Err(e.into());
        }
        let off = self.offset;
        self.offset += (payload.len() + TRAILER_LEN) as u64;
        Ok(off)
    }

    /// Encodes and writes the current data block and indexes it under the
    /// last entry added.
    fn flush_block(&mut self) -> Result<()> {
        let mut payload = std::mem::take(&mut self.scratch);
        self.block.finish_into(&mut payload);
        let r = self.write_block(BLOCK_DATA, &payload);
        let len = payload.len() as u32; // < 4 GiB: `write_block` checked it.
        self.scratch = payload;
        let off = r?;
        put_varint(&mut self.index, self.last_key.len() as u64);
        self.index.extend_from_slice(&self.last_key);
        self.index.extend_from_slice(&self.last_seq.to_le_bytes());
        self.index.extend_from_slice(&off.to_le_bytes());
        self.index.extend_from_slice(&len.to_le_bytes());
        Ok(())
    }

    /// Writes the filter, index and footer and syncs the file. Does not sync
    /// the directory.
    ///
    /// A table with no entries is `InvalidArgument` (maintainer decision 5).
    pub fn finish(mut self) -> Result<TableMeta> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        if self.entries == 0 {
            return Err(Error::InvalidArgument("empty table".into()));
        }
        self.flush_block()?;

        let filter = build_filter(&self.hashes, self.opts.filter_millibits_per_key);
        let filter_off = self.write_block(BLOCK_FILTER, &filter)?;
        let index = std::mem::take(&mut self.index);
        let index_off = self.write_block(BLOCK_INDEX, &index)?;

        let mut f = [0u8; FOOTER_LEN];
        f[0x00..0x08].copy_from_slice(MAGIC);
        f[0x08..0x0C].copy_from_slice(&VERSION.to_le_bytes());
        f[0x10..0x18].copy_from_slice(&filter_off.to_le_bytes());
        f[0x18..0x20].copy_from_slice(&(filter.len() as u64).to_le_bytes());
        f[0x20..0x28].copy_from_slice(&index_off.to_le_bytes());
        f[0x28..0x30].copy_from_slice(&(index.len() as u64).to_le_bytes());
        f[0x30..0x38].copy_from_slice(&self.number.to_le_bytes());
        let sum = xxh3(&f[..0x38], SEED_FILE);
        f[0x38..0x40].copy_from_slice(&sum.to_le_bytes());
        if let Err(e) = self.file.append(&f).and_then(|()| self.file.sync()) {
            self.failed = true;
            return Err(e.into());
        }
        self.offset += FOOTER_LEN as u64;

        Ok(TableMeta {
            number: self.number,
            size: self.offset,
            smallest: std::mem::take(&mut self.smallest),
            largest: std::mem::take(&mut self.last_key),
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            entries: self.entries,
        })
    }
}

/// One data block's index entry; the key lives in `Table::index_keys`.
#[derive(Debug, Clone, Copy)]
struct Handle {
    key_start: usize,
    key_end: usize,
    seq: Seq,
    offset: u64,
    len: u32,
}

/// Where a data block lives (guardrail G2: blocks are found only through
/// index handles, never by adding up block lengths). `index` is the block's
/// position in the table's index, so a scan can ask for the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockHandle {
    pub index: usize,
    pub offset: u64,
    /// Payload length; the 16-byte trailer follows.
    pub len: u32,
}

/// A data block read by handle: verified against its trailer and parsed.
/// This is what the block cache holds (slice 012), so a hit is searched
/// with no checksum and no re-parse.
///
/// `buf` exposes the payload. Its storage is, as read, the buffer the block
/// was read into: on an uncached `StdFs`, the aligned buffer of the aligned
/// read, which is not copied out of on a read that does not fill the cache
/// (slice 015, requirement 3).
///
/// A block entering the cache is right-sized first (slice 021,
/// [`DataBlock::right_sized`]): if its buffer is larger than the framed
/// block, the payload is copied once into a buffer of exactly its length
/// and the read buffer is dropped, so the cache never holds the aligned
/// range around a block.
#[derive(Debug)]
pub(crate) struct DataBlock {
    buf: BlockBuf,
    layout: BlockLayout,
}

impl DataBlock {
    pub(crate) fn reader(&self, kernels: &'static Kernels) -> BlockReader<'_> {
        BlockReader::from_layout(&self.buf, self.layout, kernels)
    }

    /// The bytes the block cache charges for this block besides
    /// `cache::ENTRY_OVERHEAD`: the whole buffer that holds it, so the
    /// charge is the memory held. For a cached block (always right-sized,
    /// slice 021) that is the framed block, payload plus the 16-byte
    /// trailer, when it was read into a buffer of exactly that size
    /// (`SimFs`, the default `read_block`, a cached `StdFs`), and the
    /// payload alone when it was copied out of a larger buffer (an
    /// uncached `StdFs`'s aligned read). Cached blocks are always read into
    /// fresh buffers, never a reused, larger one (review 1, L2).
    fn cache_len(&self) -> u64 {
        self.buf.alloc_len() as u64
    }

    /// This block in a buffer of its own size, for the cache (slice 021,
    /// requirement 1). A buffer no larger than the framed block (payload
    /// plus trailer) is kept as is, with no copy and no allocation
    /// (requirement 3). A larger one, such as the aligned range of an
    /// uncached read, has the payload copied once into a fresh buffer of
    /// exactly the payload's length and is dropped. The verified layout
    /// carries over: offsets in it are relative to the payload, which the
    /// copy keeps byte for byte, so the copy is neither re-checksummed nor
    /// re-parsed (requirement 4).
    ///
    /// If the copy's allocation fails the block is returned as read: its
    /// charge is still the memory it holds.
    fn right_sized(self) -> DataBlock {
        let len = self.buf.len();
        if self.buf.alloc_len() <= len.saturating_add(TRAILER_LEN) {
            return self;
        }
        // Copied into fresh memory, never zero-filled first (slice 022).
        let Ok(copy) = AlignedBuf::copy_from(&self.buf, 1) else {
            return self;
        };
        match BlockBuf::new(copy, 0, len) {
            Ok(buf) => DataBlock {
                buf,
                layout: self.layout,
            },
            // Not reached: `copy` is exactly `len` bytes.
            Err(_) => self,
        }
    }
}

/// The block cache a `Db` shares between its tables.
pub(crate) type SharedCache = Arc<BlockCache<DataBlock>>;

/// An open, verified table.
///
/// `open` verifies the footer (checksum, version, file number), the filter
/// and index blocks (trailers and structure), and that the data blocks named
/// by the index tile the file up to the filter. Data blocks are read and
/// verified when used.
#[derive(Debug)]
pub struct Table {
    file: Arc<dyn ReadableFile>,
    /// The file number: the first half of the block cache key.
    number: u64,
    /// The store's block cache, if it has one.
    cache: Option<SharedCache>,
    kernels: &'static Kernels,
    /// The `GF1` payload; checked by `FilterReader::parse` at open.
    filter: Vec<u8>,
    filter_blocks: u32,
    index: Vec<Handle>,
    index_keys: Vec<u8>,
    /// SIMD fence index over `index` (slice 017): how `resolve_get` and
    /// `resolve_seek` search it.
    fence: FenceIndex,
}

/// The index entries as the fence index reads them.
#[derive(Debug, Clone, Copy)]
struct IndexKeys<'a> {
    index: &'a [Handle],
    keys: &'a [u8],
}

impl FenceKeys for IndexKeys<'_> {
    #[inline]
    fn count(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn key(&self, i: usize) -> &[u8] {
        // `parse_index` built every range inside `keys`.
        self.index
            .get(i)
            .and_then(|h| self.keys.get(h.key_start..h.key_end))
            .unwrap_or_default()
    }

    #[inline]
    fn seq(&self, i: usize) -> Seq {
        self.index.get(i).map_or(0, |h| h.seq)
    }
}

/// Reads `len` bytes at `off`.
fn read_at(file: &dyn ReadableFile, off: u64, len: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(len).map_err(|_| Error::corruption("table block length overflow"))?;
    let mut buf = vec![0u8; len];
    file.read_exact_at(off, &mut buf)?;
    Ok(buf)
}

impl Table {
    /// Opens and verifies the footer, including that it names `number`.
    pub fn open(fs: &Arc<dyn Fs>, path: &Path, number: u64) -> Result<Arc<Table>> {
        Self::open_with_kernels(fs, path, number, gluon_simd::kernels())
    }

    /// As `open`, using `kernels` for every block search. Tests use this to
    /// force a SIMD level; results must not depend on it.
    pub fn open_with_kernels(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        kernels: &'static Kernels,
    ) -> Result<Arc<Table>> {
        Self::open_inner(fs, path, number, kernels, None)
    }

    /// As `open`, reading data blocks through `cache` (slice 012). Index
    /// and filter blocks stay in the table, outside the cache.
    pub(crate) fn open_cached(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        cache: Option<SharedCache>,
    ) -> Result<Arc<Table>> {
        Self::open_inner(fs, path, number, gluon_simd::kernels(), cache)
    }

    fn open_inner(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        kernels: &'static Kernels,
        cache: Option<SharedCache>,
    ) -> Result<Arc<Table>> {
        let file = fs.open(path)?;
        let size = file.len();
        let body = size
            .checked_sub(FOOTER_LEN as u64)
            .ok_or_else(|| Error::corruption("table shorter than its footer"))?;
        let mut f = [0u8; FOOTER_LEN];
        file.read_exact_at(body, &mut f)?;
        if &f[0x00..0x08] != MAGIC {
            return Err(Error::corruption("table footer: bad magic"));
        }
        if get_u64(&f, 0x38) != xxh3(&f[..0x38], SEED_FILE) {
            return Err(Error::corruption("table footer checksum mismatch"));
        }
        if get_u32(&f, 0x08) != VERSION || get_u32(&f, 0x0C) != 0 {
            return Err(Error::corruption("table footer: unknown version or flags"));
        }
        let found = get_u64(&f, 0x30);
        if found != number {
            return Err(Error::corruption(format!(
                "table {}: footer names file {found}, expected {number}",
                path.display()
            )));
        }
        let filter_off = get_u64(&f, 0x10);
        let filter_len = get_u64(&f, 0x18);
        let index_off = get_u64(&f, 0x20);
        let index_len = get_u64(&f, 0x28);
        let framed_end = |off: u64, len: u64| {
            off.checked_add(len)
                .and_then(|e| e.checked_add(TRAILER_LEN as u64))
        };
        if framed_end(filter_off, filter_len) != Some(index_off)
            || framed_end(index_off, index_len) != Some(body)
        {
            return Err(Error::corruption(
                "table footer: filter and index do not tile the file",
            ));
        }

        let mut filter = read_at(&*file, filter_off, filter_len + TRAILER_LEN as u64)?;
        let plen = check_trailer(&filter, BLOCK_FILTER)?;
        filter.truncate(plen);
        let filter_blocks = FilterReader::parse(&filter)?.n_blocks();

        let framed = read_at(&*file, index_off, index_len + TRAILER_LEN as u64)?;
        let plen = check_trailer(&framed, BLOCK_INDEX)?;
        let (index, index_keys) = parse_index(&framed[..plen], filter_off)?;
        let fence = FenceIndex::build(&IndexKeys {
            index: &index,
            keys: &index_keys,
        });

        Ok(Arc::new(Table {
            file,
            number,
            cache,
            kernels,
            filter,
            filter_blocks,
            index,
            index_keys,
            fence,
        }))
    }

    fn handle_key(&self, h: &Handle) -> &[u8] {
        &self.index_keys[h.key_start..h.key_end]
    }

    // Guardrail G3: a point lookup is three separable steps, so a batch
    // pipeline can run each step across many keys.
    //   1. resolve a key to a block handle: in-memory index, no I/O;
    //   2. read a block by handle;
    //   3. search the block.
    // `get_hashed` composes them; the key hash is passed in.

    /// Handle of data block `i`, if the table has one.
    pub(crate) fn block_handle(&self, i: usize) -> Option<BlockHandle> {
        self.index.get(i).map(|h| BlockHandle {
            index: i,
            offset: h.offset,
            len: h.len,
        })
    }

    /// Step 1 for a point lookup. The index holds each block's last internal
    /// key, so the first block whose last `(key, seq)` is at or above
    /// `(key, snapshot)` in internal order is the only block that can hold
    /// the newest visible version, even when the key's versions span blocks
    /// (E-B4): every earlier block ends below it, and that block's last
    /// entry is at or above it. No I/O.
    ///
    /// The search goes through the fence index (slice 017), which equals
    /// `partition_point` of `cmp_internal(index key, key, snapshot) ==
    /// Less` over the index.
    pub(crate) fn resolve_get(&self, key: &[u8], snapshot: Seq) -> Option<BlockHandle> {
        self.block_handle(self.resolve_get_position(key, snapshot))
    }

    /// Step 1 for a seek: the block holding the first entry whose user key
    /// is `>= key`. Every earlier block ends below `key`. No I/O. Through
    /// the fence index, as `resolve_get`.
    pub(crate) fn resolve_seek(&self, key: &[u8]) -> Option<BlockHandle> {
        self.block_handle(self.resolve_seek_position(key))
    }

    /// The index entries, for the fence index.
    #[inline]
    fn index_keys(&self) -> IndexKeys<'_> {
        IndexKeys {
            index: &self.index,
            keys: &self.index_keys,
        }
    }

    /// Step 2, into `spare` if the file can reuse it (iterators pass the
    /// last block's buffer). One `ReadableFile::read_block` call: the
    /// block stays in the buffer the file read it into (slice 015); only
    /// [`Table::fill`] copies it, when it enters the cache (slice 021).
    fn read_block_with(&self, h: BlockHandle, spare: Option<BlockBuf>) -> Result<DataBlock> {
        let framed = h.len as usize + TRAILER_LEN;
        let mut buf = self.file.read_block(h.offset, framed, spare)?;
        let plen = check_trailer(&buf, BLOCK_DATA)?;
        buf.truncate(plen);
        let layout = BlockLayout::parse(&buf)?;
        Ok(DataBlock { buf, layout })
    }

    /// Step 2: reads, verifies and parses the data block at `h`. Bypasses
    /// the cache.
    pub(crate) fn read_block(&self, h: BlockHandle) -> Result<DataBlock> {
        self.read_block_with(h, None)
    }

    /// The cached block at `h`, if the store has a cache and it holds the
    /// block: no `Fs` call, no checksum, no parse.
    fn cached(&self, h: BlockHandle) -> Option<Arc<DataBlock>> {
        self.cache.as_ref()?.get(self.number, h.offset)
    }

    /// Caches `block`, the verified block at `h`, right-sized first
    /// (slice 021), and returns it as cached: the caller uses the same
    /// `Arc`, so a fill allocates one `Arc` and, for an oversized read
    /// buffer, one copy. With no cache it only wraps `block`: nothing is
    /// copied.
    fn fill(&self, h: BlockHandle, block: DataBlock) -> Arc<DataBlock> {
        let Some(c) = &self.cache else {
            return Arc::new(block);
        };
        let b = Arc::new(block.right_sized());
        c.insert(self.number, h.offset, Arc::clone(&b), b.cache_len());
        b
    }

    /// Step 2 through the block cache (slice 012, requirement 4): probe the
    /// cache; on a miss read and verify the block, and cache it if `fill`.
    /// A block that fails verification is an error and is not cached.
    pub(crate) fn block(&self, h: BlockHandle, fill: bool) -> Result<Arc<DataBlock>> {
        if let Some(b) = self.cached(h) {
            return Ok(b);
        }
        let b = self.read_block(h)?;
        Ok(if fill { self.fill(h, b) } else { Arc::new(b) })
    }

    /// Step 3: the newest version of `key` in `block` with `seq <= snapshot`.
    pub(crate) fn search_block(
        &self,
        block: &DataBlock,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
    ) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        block.reader(self.kernels).get_hashed(key, hash, snapshot)
    }

    /// The newest version of `key` with `seq <= snapshot`. Probes the filter,
    /// then reads at most one block (see [`Table::resolve_get`]).
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        self.get_hashed(key, key_hash(key), snapshot)
    }

    /// As [`Table::get`], with the caller's `key_hash(key)`.
    pub(crate) fn get_hashed(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
    ) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        if !self.may_contain(hash) {
            return Ok(None);
        }
        let Some(h) = self.resolve_get(key, snapshot) else {
            return Ok(None);
        };
        // A point read fills the cache.
        let block = self.block(h, true)?;
        self.search_block(&block, key, hash, snapshot)
    }

    /// Number of data blocks: entries in the index.
    pub fn block_count(&self) -> usize {
        self.index.len()
    }

    /// Index entry `i`: data block `i`'s last internal key `(key, seq)`.
    pub fn index_entry(&self, i: usize) -> Option<(&[u8], Seq)> {
        self.index.get(i).map(|h| (self.handle_key(h), h.seq))
    }

    /// The position of the block [`Table::resolve_get`] picks for `(key,
    /// snapshot)`, found through the fence index (slice 017), or
    /// `block_count()` if none.
    pub fn resolve_get_position(&self, key: &[u8], snapshot: Seq) -> usize {
        self.fence
            .search_get(&self.index_keys(), key, snapshot, self.kernels)
    }

    /// The position of the block [`Table::resolve_seek`] picks for `key`,
    /// found through the fence index (slice 017), or `block_count()` if
    /// none.
    pub fn resolve_seek_position(&self, key: &[u8]) -> usize {
        self.fence
            .search_seek(&self.index_keys(), key, self.kernels)
    }

    /// Bytes of memory the fence index built at open holds (slice 017,
    /// requirement 3).
    pub fn fence_memory_bytes(&self) -> usize {
        self.fence.memory_bytes()
    }

    /// Bytes of memory the table's in-memory index holds: the handles, the
    /// index keys and the fence index (slice 017, requirement 3).
    pub fn index_memory_bytes(&self) -> usize {
        size_of::<Handle>() * self.index.capacity()
            + self.index_keys.capacity()
            + self.fence.memory_bytes()
    }

    /// Filter probe for a `key_hash`.
    pub fn may_contain(&self, hash: u64) -> bool {
        FilterReader::from_parsed(&self.filter, self.filter_blocks).may_contain(hash)
    }

    /// An iterator positioned before the first entry. It probes the block
    /// cache and fills it, as a user scan does.
    pub fn iter(self: &Arc<Self>) -> TableIter {
        self.iter_with(true)
    }

    /// An iterator that probes the block cache and fills it only if `fill`.
    /// User scans fill; flush and compaction do not (slice 012, ruling).
    pub(crate) fn iter_with(self: &Arc<Self>, fill: bool) -> TableIter {
        TableIter::new(Arc::clone(self), fill)
    }
}

/// Parses and checks the index payload: entries fill it exactly, keys are
/// strictly increasing in internal order, and the handles tile
/// `0..data_end` with no gaps.
fn parse_index(payload: &[u8], data_end: u64) -> Result<(Vec<Handle>, Vec<u8>)> {
    let mut r = Reader::new(payload);
    let mut index: Vec<Handle> = Vec::new();
    let mut keys: Vec<u8> = Vec::new();
    let mut expect_off = 0u64;
    while !r.is_empty() {
        let key = r.bytes()?;
        let seq = r.u64()?;
        let offset = r.u64()?;
        let len = r.u32()?;
        if key.len() > MAX_KEY_LEN {
            return Err(Error::corruption("table index: key too long"));
        }
        if offset != expect_off {
            return Err(Error::corruption("table index: data blocks not contiguous"));
        }
        expect_off = offset
            .checked_add(u64::from(len) + TRAILER_LEN as u64)
            .ok_or_else(|| Error::corruption("table index: offset overflow"))?;
        if let Some(prev) = index.last() {
            let pk = &keys[prev.key_start..prev.key_end];
            if cmp_internal(pk, prev.seq, key, seq) != Ordering::Less {
                return Err(Error::corruption("table index: keys out of order"));
            }
        }
        let key_start = keys.len();
        keys.extend_from_slice(key);
        index.push(Handle {
            key_start,
            key_end: keys.len(),
            seq,
            offset,
            len,
        });
    }
    if index.is_empty() {
        return Err(Error::corruption("table index: no data blocks"));
    }
    if expect_off != data_end {
        return Err(Error::corruption(
            "table index: data blocks do not end at the filter",
        ));
    }
    Ok((index, keys))
}

/// Capacity a [`TableIter`] key buffer starts with (slice 019). A buffer
/// is sized once, on first use, so a scan passing over keys of mixed
/// lengths up to this size never grows it: hidden entries cost no
/// allocation. A longer key grows the buffer by doubling, so at most
/// `log2(MAX_KEY_LEN / KEY_BUF_BYTES)` times per buffer however many
/// entries pass.
const KEY_BUF_BYTES: usize = 128;

/// Iterates a table's entries in internal order.
///
/// Each block comes through the block cache: a cached block is used in
/// place; a missed one is read, verified and, if the iterator fills,
/// cached (slice 012, requirement 4).
///
/// It is a lending cursor (slice 019): [`TableIter::advance`] decodes the
/// next entry's user key into a buffer the iterator owns and reuses, and
/// the accessors lend the current entry until the next step. The value is
/// borrowed from the block itself. Nothing is allocated per entry once the
/// key buffers have grown to the longest key. [`TableIter::next`] copies
/// the entry out, for callers that want it owned.
#[derive(Debug)]
pub struct TableIter {
    table: Arc<Table>,
    /// Whether blocks read on a miss are cached (user scans) or not (flush
    /// and compaction).
    fill: bool,
    /// Next block to load when the current one is exhausted.
    next_block: usize,
    /// The current block, if one is loaded.
    cur: Option<Arc<DataBlock>>,
    /// A buffer to read the next missed block into: the last block's, when
    /// nothing else (no cache) held it.
    spare: Option<BlockBuf>,
    /// Next entry of the current block.
    pos: usize,
    /// Whether the fields below hold a current entry.
    valid: bool,
    /// The current entry's user key.
    key: Vec<u8>,
    /// The previous entry's user key: `advance` swaps the two buffers and
    /// decodes into `key`, so `skip_user_key` compares without copying.
    prev: Vec<u8>,
    seq: Seq,
    kind: Kind,
    /// The current entry's value: a byte range of the current block.
    value: Range<usize>,
    /// Counts the blocks this iterator has made current, so each one has
    /// its own number, never reused.
    block_no: u64,
    /// The block number `key` was last decoded from, if any: then it
    /// starts with that block's common prefix, which the next decode from
    /// the same block keeps instead of copying.
    key_block: Option<u64>,
    /// As `key_block`, for `prev`.
    prev_block: Option<u64>,
}

impl TableIter {
    fn new(table: Arc<Table>, fill: bool) -> Self {
        TableIter {
            table,
            fill,
            next_block: 0,
            cur: None,
            spare: None,
            pos: 0,
            valid: false,
            key: Vec::new(),
            prev: Vec::new(),
            seq: 0,
            kind: Kind::Value,
            value: 0..0,
            block_no: 0,
            key_block: None,
            prev_block: None,
        }
    }

    /// Points the iterator at `table`, before its first entry, keeping its
    /// buffers (a level moving to its next table).
    pub(crate) fn reset(&mut self, table: &Arc<Table>) {
        self.release();
        self.table = Arc::clone(table);
        self.next_block = 0;
        self.pos = 0;
        self.valid = false;
    }

    /// Whether blocks this iterator reads go into the cache. Such a block
    /// is read into a fresh buffer sized to it, never into `spare`: a
    /// buffer left over from a larger block (one the cache rejected, say)
    /// would be held, and its capacity kept, by every block cached after
    /// it (review 1, L2).
    fn fills(&self) -> bool {
        self.fill && self.table.cache.is_some()
    }

    /// Drops the current block, keeping its buffer for the next miss if
    /// the cache does not hold it and this iterator does not fill.
    fn release(&mut self) {
        if let Some(b) = self.cur.take()
            && !self.fills()
            && let Ok(b) = Arc::try_unwrap(b)
        {
            self.spare = Some(b.buf);
        }
    }

    /// The block at `h`, from the cache or read (and cached if `fill`).
    fn load(&mut self, h: BlockHandle) -> Result<Arc<DataBlock>> {
        if let Some(b) = self.table.cached(h) {
            return Ok(b);
        }
        let spare = if self.fills() {
            None
        } else {
            self.spare.take()
        };
        let t = &self.table;
        let b = t.read_block_with(h, spare)?;
        Ok(if self.fill { t.fill(h, b) } else { Arc::new(b) })
    }

    /// Positions the iterator so that the next step reaches the first
    /// entry whose user key is `>= key`. No entry is current until then.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        self.release();
        self.pos = 0;
        self.valid = false;
        match self.table.resolve_seek(key) {
            None => self.next_block = self.table.index.len(),
            Some(h) => {
                self.next_block = h.index;
                let b = self.load(h)?;
                self.pos = b.reader(self.table.kernels).seek(key)?;
                self.cur = Some(b);
                self.block_no += 1;
                self.next_block = h.index + 1;
            }
        }
        Ok(())
    }

    /// Steps to the next entry; `Ok(false)` at the end. A block that fails
    /// verification, or an entry that fails to decode, is an `Err` and
    /// leaves no entry current.
    pub(crate) fn advance(&mut self) -> Result<bool> {
        self.valid = false;
        loop {
            if let Some(b) = &self.cur {
                if self.pos < b.layout.len() {
                    std::mem::swap(&mut self.key, &mut self.prev);
                    std::mem::swap(&mut self.key_block, &mut self.prev_block);
                    if self.key.capacity() < KEY_BUF_BYTES {
                        // Once per buffer: typical keys then never grow it,
                        // whatever mix of key lengths the scan passes over.
                        self.key.reserve(KEY_BUF_BYTES);
                    }
                    let has_prefix = self.key_block == Some(self.block_no);
                    self.key_block = None;
                    let (seq, kind, value) = b.reader(self.table.kernels).entry_into(
                        self.pos,
                        &mut self.key,
                        has_prefix,
                    )?;
                    self.key_block = Some(self.block_no);
                    self.pos += 1;
                    self.seq = seq;
                    self.kind = kind;
                    self.value = value;
                    self.valid = true;
                    return Ok(true);
                }
                self.release();
            }
            let Some(h) = self.table.block_handle(self.next_block) else {
                return Ok(false);
            };
            let b = self.load(h)?;
            self.cur = Some(b);
            self.block_no += 1;
            self.pos = 0;
            self.next_block += 1;
        }
    }

    /// Whether the current entry's user key equals the one before it (the
    /// entry the previous step left current). Meaningful only after a step
    /// from a current entry.
    #[inline]
    pub(crate) fn same_key_as_prev(&self) -> bool {
        self.key == self.prev
    }

    /// Steps past every remaining version of the current user key, to the
    /// first entry with a larger one; `Ok(false)` at the end.
    pub(crate) fn skip_user_key(&mut self) -> Result<bool> {
        if !self.valid {
            return self.advance();
        }
        loop {
            if !self.advance()? {
                return Ok(false);
            }
            if !self.same_key_as_prev() {
                return Ok(true);
            }
        }
    }

    /// The current entry's user key (empty if there is none).
    #[inline]
    pub(crate) fn key(&self) -> &[u8] {
        if self.valid { &self.key } else { &[] }
    }

    /// The current entry's seq.
    #[inline]
    pub(crate) fn seq(&self) -> Seq {
        self.seq
    }

    /// The current entry's kind.
    #[inline]
    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    /// The current entry's value, borrowed from its block (empty if there
    /// is none).
    #[inline]
    pub(crate) fn value(&self) -> &[u8] {
        if !self.valid {
            return &[];
        }
        self.cur
            .as_deref()
            .and_then(|b| b.buf.get(self.value.clone()))
            .unwrap_or_default()
    }

    /// The next entry, copied out, or `None` at the end.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<Entry>> {
        if !self.advance()? {
            return Ok(None);
        }
        Ok(Some(Entry {
            key: self.key.clone(),
            seq: self.seq,
            kind: self.kind,
            value: self.value().to_vec(),
        }))
    }
}

/// Re-exports for the integration tests in `tests/table.rs`. Not API.
#[doc(hidden)]
pub mod testing {
    pub use super::{Table, TableBuilder, TableIter, TableMeta, TableOptions, table_path};
    pub use crate::block::{
        BLOCK_MAX_ENTRIES, BlockBuilder, BlockReader, DEFAULT_BLOCK_BYTES, Entry,
    };
    pub use crate::filter::{
        DEFAULT_MILLIBITS_PER_KEY, FilterReader, SALT, build_filter, filter_blocks,
    };
    pub use crate::iter::{ScanSource, scan_sources};

    use std::path::Path;
    use std::sync::Arc;

    use super::BlockCache;
    use crate::error::Result;
    use crate::fs::Fs;

    /// Opens a table with a block cache of its own, of `capacity` bytes
    /// (slice 021 review): what `Db` does with its shared cache.
    pub fn open_with_cache(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        capacity: u64,
    ) -> Result<Arc<Table>> {
        Table::open_cached(fs, path, number, Some(Arc::new(BlockCache::new(capacity))))
    }

    /// An iterator that probes the table's cache and fills it only if
    /// `fill`: flush and compaction iterate with `fill = false`.
    pub fn iter_with(table: &Arc<Table>, fill: bool) -> TableIter {
        table.iter_with(fill)
    }

    /// The charge of the table's own cache; 0 without one.
    pub fn cache_usage(table: &Table) -> u64 {
        table.cache.as_ref().map_or(0, |c| c.usage())
    }

    /// Reads of a data block's handle (its offset and length in the file)
    /// from a table's index made on the calling thread so far, in debug
    /// builds; `None` in release builds, which keep no counter (slice 024,
    /// acceptance 2). Reads of the index keys and seqs by the fence search
    /// are not handle reads. A block-cache hit makes none: the cache is
    /// keyed by `(table number, block index)` and the handle is read only
    /// on a miss.
    pub fn debug_handle_reads() -> Option<u64> {
        todo!("slice 024: testing::debug_handle_reads")
    }

    /// Calls to `gluon_simd::prefetch_read` the table read path made on the
    /// calling thread so far, in debug builds; `None` in release builds
    /// (slice 024, requirement 3). Always 0 more while prefetch is off.
    pub fn debug_prefetches() -> Option<u64> {
        todo!("slice 024: testing::debug_prefetches")
    }

    /// Whether the read path prefetches in this process: `false` when
    /// `GLUON_PREFETCH=0`, `true` otherwise (slice 024, requirement 3).
    pub fn prefetch_enabled() -> bool {
        todo!("slice 024: testing::prefetch_enabled")
    }

    /// Data block `index` of `table`, through the block lookup path of a
    /// point read (slice 024, requirement 1): the table's cache, if any, is
    /// probed by `(table number, index)`; on a miss the block's handle is
    /// read, and the block is read, verified and cached. Returns the
    /// block's payload length. An `index` at or past `block_count()` is an
    /// error, never a panic, and reads and caches nothing.
    pub fn block_payload_len(table: &Table, index: usize) -> Result<u64> {
        let _ = (table, index);
        todo!("slice 024: testing::block_payload_len")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimFs;

    fn fs() -> Arc<dyn Fs> {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("db")).unwrap();
        fs
    }

    #[test]
    fn builder_rejects_out_of_order_and_empty() {
        let fs = fs();
        let mut b =
            TableBuilder::new(&fs, Path::new("db/1.gtb"), 1, TableOptions::default()).unwrap();
        b.add(b"b", 5, Kind::Value, b"x").unwrap();
        for (k, s) in [(&b"a"[..], 9), (b"b", 5), (b"b", 6)] {
            assert!(matches!(
                b.add(k, s, Kind::Value, b""),
                Err(Error::InvalidArgument(_))
            ));
        }
        b.add(b"b", 4, Kind::Tombstone, b"").unwrap();
        assert!(b.finish().is_ok());

        let b = TableBuilder::new(&fs, Path::new("db/2.gtb"), 2, TableOptions::default()).unwrap();
        assert!(matches!(b.finish(), Err(Error::InvalidArgument(_))));
    }

    /// Guardrail G3: resolve (no I/O), read by handle, search, composed by
    /// `get`. With the power cut after open, resolving still works and only
    /// the read fails.
    #[test]
    fn g3_get_is_resolve_read_search() {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        fs.create_dir_all(Path::new("db")).unwrap();
        let path = Path::new("db/9.gtb");
        let o = TableOptions {
            block_bytes: 300,
            ..TableOptions::default()
        };
        let mut b = TableBuilder::new(&fs, path, 9, o).unwrap();
        let mut entries = Vec::new();
        for k in 0..40u32 {
            let key = format!("key{k:03}").into_bytes();
            for s in (1..=3u64).rev() {
                let seq = u64::from(k) * 4 + s;
                b.add(&key, seq, Kind::Value, &seq.to_le_bytes()).unwrap();
                entries.push((key.clone(), seq));
            }
        }
        b.finish().unwrap();
        let t = Table::open(&fs, path, 9).unwrap();
        assert!(t.index.len() > 3);

        for (key, seq) in &entries {
            let hash = key_hash(key);
            for snap in [*seq, MAX_SEQ, 0] {
                let want = t.get(key, snap).unwrap();
                let got = match t.resolve_get(key, snap) {
                    None => None,
                    Some(h) => {
                        let block = t.read_block(h).unwrap();
                        t.search_block(&block, key, hash, snap).unwrap()
                    }
                };
                assert_eq!(got, want);
            }
        }

        let handles: Vec<BlockHandle> = entries
            .iter()
            .filter_map(|(k, s)| t.resolve_get(k, *s))
            .collect();
        sim.cut_power();
        for (k, s) in &entries {
            assert!(t.resolve_get(k, *s).is_some(), "resolve does no I/O");
            assert!(t.resolve_seek(k).is_some());
        }
        assert!(
            t.read_block(handles[0]).is_err(),
            "the read is the only I/O"
        );
    }

    #[test]
    fn get_absent_key_inside_the_key_range() {
        // `b` sorts between the table's keys; whether the filter or the block
        // rejects it, the answer is None.
        let fs = fs();
        let path = Path::new("db/3.gtb");
        let mut b = TableBuilder::new(&fs, path, 3, TableOptions::default()).unwrap();
        b.add(b"a", 1, Kind::Value, b"1").unwrap();
        b.add(b"c", 1, Kind::Value, b"3").unwrap();
        b.finish().unwrap();
        let t = Table::open(&fs, path, 3).unwrap();
        assert_eq!(
            t.get(b"a", MAX_SEQ).unwrap(),
            Some((1, Kind::Value, b"1".to_vec()))
        );
        assert_eq!(t.get(b"b", MAX_SEQ).unwrap(), None);
    }
}
