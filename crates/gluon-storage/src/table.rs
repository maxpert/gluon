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
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering as AtomicOrdering};
use std::sync::{Arc, LazyLock};

use gluon_simd::Kernels;
use gluon_sys::SharedBuf;

use crate::block::{
    BLOCK_MAX_ENTRIES, BlockBuilder, BlockLayout, BlockReader, DEFAULT_BLOCK_BYTES, Entry,
};
use crate::budget::{self, Charge, Ledger};
use crate::cache::BlockCache;
use crate::coding::{Reader, SEED_FILE, get_u32, get_u64, put_varint, xxh3, xxh3_parts};
use crate::error::{Error, Result};
use crate::fence::{FenceIndex, FenceKeys};
use crate::filter::{DEFAULT_MILLIBITS_PER_KEY, FilterBuilder, FilterReader, HashChunks};
use crate::fs::{BlockBuf, Fs, ReadableFile, WritableFile};
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq, cmp_internal, key_hash};
use crate::table_cache::{FileSlot, MetaCharge, OpenFile, TableCache};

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
    /// `key_hash` of each distinct user key, for the filter, in fixed
    /// chunks (slice 028); empty if the caller hands the hashes to
    /// [`TableBuilder::finish_with_key_hashes`] instead.
    hashes: HashChunks,
    /// Whether `add` keeps the filter hashes.
    keep_hashes: bool,
    /// Distinct user keys added.
    keys: u64,
    last_key: Vec<u8>,
    last_seq: Seq,
    last_hash: u64,
    smallest: Vec<u8>,
    min_seq: Seq,
    max_seq: Seq,
    entries: u64,
    /// A write failed; the file is unusable.
    failed: bool,
    /// The builder's working buffers (blocks, filter hashes, keys),
    /// charged to the background share, and the table's metadata in
    /// construction (the index and the filter), charged to the metadata
    /// share (slice 028). Released when the builder is finished or
    /// dropped, before the table is opened and charged as metadata. In a
    /// store, the metadata charge makes room in the table cache before it
    /// grows (slice 029).
    charge: Option<(Charge, MetaCharge)>,
}

/// Bytes of a block builder's per-entry columns when full: 256 entries of
/// key end, value end and seq (8 bytes each), kind and tag (1 each).
const BLOCK_COLUMNS_BYTES: usize = 256 * 26;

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
            hashes: HashChunks::default(),
            keep_hashes: true,
            keys: 0,
            last_key: Vec::new(),
            last_seq: 0,
            last_hash: 0,
            smallest: Vec::new(),
            min_seq: 0,
            max_seq: 0,
            entries: 0,
            failed: false,
            charge: None,
        })
    }

    /// Charges the builder's buffers to `ledger` as they grow (slice 028):
    /// its working buffers to the background share, the index and filter
    /// it builds to the metadata share.
    pub(crate) fn charged(mut self, ledger: &Arc<Ledger>) -> Self {
        self.charge = Some((
            Charge::new(ledger, budget::Kind::Background, 0),
            MetaCharge::new(ledger, None),
        ));
        self.recharge(0);
        self
    }

    /// As [`TableBuilder::charged`], to the ledger of a store's table
    /// cache, whose metadata charge evicts loaded tables before it grows
    /// past the share (slice 029).
    pub(crate) fn charged_in(mut self, tables: &Arc<TableCache>) -> Self {
        self.charge = Some((
            Charge::new(tables.ledger(), budget::Kind::Background, 0),
            MetaCharge::in_cache(tables),
        ));
        self.recharge(0);
        self
    }

    /// Distinct user keys added so far.
    pub(crate) fn keys(&self) -> u64 {
        self.keys
    }

    /// `add` does not keep filter hashes: the caller hands them to
    /// [`TableBuilder::finish_with_key_hashes`] (slice 028: a flush
    /// re-reads them from its memtable rather than hold 8 bytes a key).
    pub(crate) fn without_hashes(mut self) -> Self {
        self.keep_hashes = false;
        self
    }

    /// Bytes the builder's working buffers hold: the filter hashes, the
    /// encode buffer, the block builder (counted as its full columns plus
    /// the encode buffer's size again: its heaps hold about one block,
    /// which is what the encode buffer grew to) and the key buffers.
    fn working_bytes(&self) -> usize {
        self.hashes.memory_bytes()
            + 2 * self.scratch.capacity()
            + BLOCK_COLUMNS_BYTES
            + self.last_key.capacity()
            + self.smallest.capacity()
    }

    /// Updates the charges; `filter` is the filter buffer's size, once
    /// built.
    fn recharge(&mut self, filter: usize) {
        let working = self.working_bytes() as u64;
        let metadata = (self.index.capacity() + filter) as u64;
        if let Some((w, m)) = &mut self.charge {
            w.set(working);
            m.set(metadata);
        }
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
            if self.keep_hashes {
                self.hashes.push(hash);
            }
            self.keys += 1;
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
        self.recharge(0);
        Ok(())
    }

    /// Writes the filter, index and footer and syncs the file. Does not sync
    /// the directory.
    ///
    /// A table with no entries is `InvalidArgument` (maintainer decision 5).
    pub fn finish(self) -> Result<TableMeta> {
        self.finish_with_key_hashes(|_| {})
    }

    /// As [`TableBuilder::finish`], for a builder made
    /// [`TableBuilder::without_hashes`]: `each` must pass `key_hash` of
    /// every distinct user key added, once each, to the function it is
    /// given. A count that differs from the keys added is
    /// `InvalidArgument`. With a builder that kept its hashes, `each` is
    /// not called.
    pub(crate) fn finish_with_key_hashes(
        mut self,
        each: impl FnOnce(&mut dyn FnMut(u64)),
    ) -> Result<TableMeta> {
        if self.failed {
            return Err(Error::Poisoned);
        }
        if self.entries == 0 {
            return Err(Error::InvalidArgument("empty table".into()));
        }
        self.flush_block()?;

        let m = self.opts.filter_millibits_per_key;
        let filter = if self.keep_hashes {
            self.hashes.build(m)
        } else {
            let mut f = FilterBuilder::new(self.keys as usize, m);
            each(&mut |h| f.add(h));
            if f.added() as u64 != self.keys {
                return Err(Error::InvalidArgument(format!(
                    "table filter: {} key hashes for {} keys",
                    f.added(),
                    self.keys
                )));
            }
            f.finish()
        };
        self.recharge(filter.capacity());
        let filter_off = self.write_block(BLOCK_FILTER, &filter)?;
        let filter_len = filter.len();
        drop(filter);
        let index = std::mem::take(&mut self.index);
        let index_off = self.write_block(BLOCK_INDEX, &index)?;

        let mut f = [0u8; FOOTER_LEN];
        f[0x00..0x08].copy_from_slice(MAGIC);
        f[0x08..0x0C].copy_from_slice(&VERSION.to_le_bytes());
        f[0x10..0x18].copy_from_slice(&filter_off.to_le_bytes());
        f[0x18..0x20].copy_from_slice(&(filter_len as u64).to_le_bytes());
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

        let mut largest = std::mem::take(&mut self.last_key);
        largest.shrink_to_fit();
        Ok(TableMeta {
            number: self.number,
            size: self.offset,
            smallest: std::mem::take(&mut self.smallest),
            largest,
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            entries: self.entries,
        })
    }
}

/// One data block's index key, `(key, seq)`: the block's last internal
/// key, whose bytes live in `Table::index_keys`. What the fence search
/// reads.
#[derive(Debug, Clone, Copy)]
struct IndexKey {
    key_start: usize,
    key_end: usize,
    seq: Seq,
}

/// One data block's handle: its place in the file. Kept apart from the
/// index keys (slice 024, requirement 1): a point read searches the keys,
/// probes the block cache by the block's position, and reads the handle
/// only on a miss, so a hit touches no handle's cache line.
#[derive(Debug, Clone, Copy)]
struct Handle {
    offset: u64,
    /// Payload length; the 16-byte trailer follows.
    len: u32,
}

mod handles {
    //! A table's block handles, behind one counted accessor (review L3):
    //! the vector is private to this module, so the rest of `table.rs`
    //! can read a handle only through [`Handles::get`], which counts it
    //! for `testing::debug_handle_reads`.

    use super::Handle;

    /// Each data block's handle, in index order.
    #[derive(Debug)]
    pub(super) struct Handles(Vec<Handle>);

    impl Handles {
        pub(super) fn new(v: Vec<Handle>) -> Handles {
            Handles(v)
        }

        /// Handle `i`, if any: a handle read, counted in debug builds.
        #[inline]
        pub(super) fn get(&self, i: usize) -> Option<Handle> {
            #[cfg(debug_assertions)]
            super::HANDLE_READS.with(|c| c.set(c.get() + 1));
            self.0.get(i).copied()
        }

        /// Bytes of memory the handles hold. Reads no handle.
        pub(super) fn memory_bytes(&self) -> usize {
            size_of::<Handle>() * self.0.capacity()
        }
    }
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

// ---------------------------------------------------------------------------
// Prefetch (slice 024, requirement 3)

/// Whether the read path prefetches: read once per process from
/// `GLUON_PREFETCH`, where `0` turns it off (for A/B runs); on otherwise.
static PREFETCH: LazyLock<bool> =
    LazyLock::new(|| std::env::var("GLUON_PREFETCH").map_or(true, |v| v.trim() != "0"));

/// Whether the read path prefetches in this process.
#[inline]
pub(crate) fn prefetch_on() -> bool {
    *PREFETCH
}

/// The stride of [`prefetch_span`]: the smallest cache line of the targets
/// Gluon runs on (x86-64). Apple's 128-byte lines take two hints each, the
/// second one a no-op.
const LINE: usize = 64;

/// Most bytes of a block's front region a cache hit prefetches: 16 groups
/// of 128 bytes, what the groups of a full narrow `GB1` block take. A
/// larger front region (a full block of long keys) leaves its far key heap
/// to demand loads.
const FRONT_MAX: usize = 2048;

/// Most bytes of a value a point read prefetches. A longer value is copied
/// front to back, which the hardware prefetcher follows.
pub(crate) const VALUE_PREFETCH_BYTES: usize = 512;

#[cfg(debug_assertions)]
thread_local! {
    /// Reads of a data block's handle on this thread (`testing`).
    static HANDLE_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Calls to `prefetch_read` by the read path on this thread.
    static PREFETCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Prefetches every line of `data[from..to]` (clamped to `data`), whatever
/// [`prefetch_on`] says: callers check it first. A hint only; nothing
/// depends on it.
#[inline]
pub(crate) fn prefetch_span(data: &[u8], from: usize, to: usize) {
    let to = to.min(data.len());
    if from >= to {
        return;
    }
    let base = data.as_ptr();
    // From the start of the line holding `from`; a hint for an address
    // before `data` is harmless (a prefetch never faults or reads).
    let first = base.wrapping_add(from);
    let mut p = first.wrapping_sub(first.addr() % LINE);
    let end = base.wrapping_add(to).addr();
    while p.addr() < end {
        gluon_simd::prefetch_read(p);
        #[cfg(debug_assertions)]
        PREFETCHES.with(|c| c.set(c.get() + 1));
        p = p.wrapping_add(LINE);
    }
}

// ---------------------------------------------------------------------------
// Blocks

/// A verified data block as the block cache holds it (slice 024,
/// requirement 2): one allocation, the block's payload followed by its
/// reference count ([`SharedBuf`]). Following the cache's handle lands on
/// the payload's first line, the `GB1` header, and the layout is read back
/// from it ([`BlockLayout::from_verified`]) instead of being stored beside
/// it, so nothing else is allocated and nothing else is followed.
///
/// Made only by [`CachedBlock::new`], from a block whose trailer and
/// layout [`Table::read_block`] checked, and never written after: that is
/// what lets a hit skip the checks.
///
/// - **Exact read** (`SimFs`, the default `read_block`, a cached `StdFs`):
///   the block was read into a buffer of exactly its framed length. That
///   buffer is adopted with no copy, and the count takes the place of the
///   16-byte trailer. The charge is the whole allocation, the framed
///   length.
/// - **Oversized read** (an uncached `StdFs`'s aligned range): the payload
///   is copied once into a fresh allocation of the payload plus the count
///   (slice 021's copy, now with the count in it), and the read buffer is
///   dropped. The charge is the copy's whole allocation: the payload, its
///   padding to the count's alignment and the count (maintainer ruling,
///   rule 8: an honest charge).
#[derive(Debug, Clone)]
pub(crate) struct CachedBlock(SharedBuf);

impl CachedBlock {
    /// `buf`, a verified block's payload (its range ends at the payload,
    /// the trailer cut off), as a cached block, and the bytes to charge
    /// for it: always the whole allocation the cache keeps (see the type). On a failed allocation, the block as read
    /// (`Err(Some)`), or nothing (`Err(None)`) if the buffer was already
    /// given up.
    fn new(buf: BlockBuf) -> std::result::Result<(CachedBlock, u64), Option<BlockBuf>> {
        let plen = buf.len();
        let framed = plen + TRAILER_LEN;
        if buf.alloc_len() != framed {
            // Copied into fresh memory, line-aligned, never zero-filled
            // first (slice 022).
            return match SharedBuf::copy_from(&buf, LINE) {
                Ok(s) => {
                    let charge = s.alloc_len() as u64;
                    Ok((CachedBlock(s), charge))
                }
                Err(_) => Err(Some(buf)),
            };
        }
        // The buffer is exactly the framed block, so the range starts at
        // its first byte, and the trailer's 16 bytes hold the count.
        match SharedBuf::adopt(buf.into_inner(), plen) {
            Ok(s) => Ok((CachedBlock(s), framed as u64)),
            // Not reached where `malloc` aligns to 8 or more: the count's
            // place is not aligned. Copy, as for an oversized read.
            Err(inner) => inner
                .get(..plen)
                .and_then(|p| SharedBuf::copy_from(p, LINE).ok())
                .map(|s| {
                    let charge = s.alloc_len() as u64;
                    (CachedBlock(s), charge)
                })
                .ok_or(None),
        }
    }
}

/// The bytes of a [`DataBlock`]: shared with the cache, or as read.
#[derive(Debug)]
enum BlockBytes {
    Cached(CachedBlock),
    /// The buffer the file read the block into: on an uncached `StdFs`,
    /// the aligned buffer of the aligned read, which a read that does not
    /// fill the cache never copies out of (slice 015).
    Read(BlockBuf),
}

impl Deref for BlockBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            BlockBytes::Cached(b) => &b.0,
            BlockBytes::Read(b) => b,
        }
    }
}

/// A data block, verified against its trailer and parsed: its payload and
/// its checked layout. A miss reads one by handle; a cache hit makes one
/// from the cached bytes with no checksum and no parse (slice 012).
///
/// A block entering the cache becomes a [`CachedBlock`] (slices 021 and
/// 024): the read buffer itself if it is exactly the framed block, else a
/// right-sized copy, so the cache never holds the aligned range around a
/// block.
#[derive(Debug)]
pub(crate) struct DataBlock {
    bytes: BlockBytes,
    layout: BlockLayout,
}

impl DataBlock {
    pub(crate) fn reader(&self, kernels: &'static Kernels) -> BlockReader<'_> {
        BlockReader::from_layout(&self.bytes, self.layout, kernels)
    }

    /// The block's payload.
    #[inline]
    fn payload(&self) -> &[u8] {
        &self.bytes
    }

    /// A cache hit's block: the layout read back from its header.
    #[inline]
    fn from_cached(b: CachedBlock) -> Result<DataBlock> {
        let layout = BlockLayout::from_verified(&b.0)?;
        Ok(DataBlock {
            bytes: BlockBytes::Cached(b),
            layout,
        })
    }
}

/// The block cache a `Db` shares between its tables: verified data blocks,
/// each held as one [`CachedBlock`] allocation, keyed by `(table number,
/// block index)`.
pub(crate) type SharedCache = Arc<BlockCache<DataBlock, CachedBlock>>;

/// An open, verified table.
///
/// `open` verifies the footer (checksum, version, file number), the filter
/// and index blocks (trailers and structure), and that the data blocks named
/// by the index tile the file up to the filter. Data blocks are read and
/// verified when used.
#[derive(Debug)]
pub struct Table {
    /// Where data blocks are read from on a block-cache miss.
    file: FileSrc,
    /// The file number: the first half of the block cache key.
    number: u64,
    /// The store's block cache, if it has one.
    cache: Option<SharedCache>,
    kernels: &'static Kernels,
    /// The `GF1` payload; checked by `FilterReader::parse` at open.
    filter: Vec<u8>,
    filter_blocks: u32,
    /// Each data block's last internal key, in order.
    index: Vec<IndexKey>,
    index_keys: Vec<u8>,
    /// Each data block's handle, in the same order: read only on a cache
    /// miss (slice 024).
    handles: handles::Handles,
    /// SIMD fence index over `index` (slice 017): how point reads and
    /// seeks find a block's position.
    fence: FenceIndex,
    /// How many bytes from a block's start a cache hit prefetches: the
    /// largest front region (bytes before the value heap) of the blocks
    /// this table has cached, capped at [`FRONT_MAX`]. Derived from the
    /// table's own blocks as they are cached, so it follows the data, not
    /// the machine (slice 024, requirement 3).
    front: AtomicU32,
    /// The table cache's reference bit (slice 029): set on access, cleared
    /// by the CLOCK hand.
    used: AtomicBool,
    /// The table's metadata ([`Table::metadata_bytes`]), charged to the
    /// store's metadata share while the table lives (slice 028), so a
    /// table a compaction removed counts until its last reader drops it.
    charge: Option<MetaCharge>,
}

/// Where a table's data blocks are read from (slice 029).
#[derive(Debug)]
enum FileSrc {
    /// Opened with the table and kept open while it lives: a table opened
    /// outside a store's table cache.
    Fixed(Arc<dyn ReadableFile>),
    /// Through the table cache, which opens and closes it within
    /// `max_open_files`.
    Cached {
        slot: Arc<FileSlot>,
        cache: Arc<TableCache>,
    },
}

/// Bytes an open table holds besides its filter and index
/// ([`Table::metadata_bytes`]): the `Table`, the engine's `TableHandle`,
/// the file slot and the open file (slice 029) with their `Arc` counts,
/// the filter buffer's spare capacity (the trailer `open` cuts off), and
/// the file handle, estimated at 64 bytes.
pub(crate) const TABLE_OVERHEAD: usize = size_of::<Table>()
    + size_of::<crate::table_cache::TableHandle>()
    + size_of::<FileSlot>()
    + size_of::<OpenFile>()
    + 4 * 2 * size_of::<usize>()
    + TRAILER_LEN
    + 64;

/// The index entries as the fence index reads them.
#[derive(Debug, Clone, Copy)]
struct IndexKeys<'a> {
    index: &'a [IndexKey],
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

/// What `open` reads of a table: its verified filter and index, and the
/// fence built over the index.
struct Parts {
    filter: Vec<u8>,
    filter_blocks: u32,
    index: Vec<IndexKey>,
    index_keys: Vec<u8>,
    handles: Vec<Handle>,
    fence: FenceIndex,
}

impl Parts {
    /// Reads and verifies the footer (checksum, version, file number),
    /// then the filter and index blocks. `reserve` is told, before the
    /// filter and index are read, about how many bytes of memory the load
    /// may take at most: the filter, the framed index, and the index again
    /// as parsed, with room for its vectors' growth (slice 029: the table
    /// cache makes room for it first; the charge is set exactly after).
    fn read(
        file: &dyn ReadableFile,
        path: &Path,
        number: u64,
        mut reserve: impl FnMut(u64),
    ) -> Result<Parts> {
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
        // The blocks tile the file, so their lengths are below its size.
        reserve(
            filter_len
                .saturating_add(index_len.saturating_mul(4))
                .saturating_add(TABLE_OVERHEAD as u64),
        );

        let mut filter = read_at(file, filter_off, filter_len + TRAILER_LEN as u64)?;
        let plen = check_trailer(&filter, BLOCK_FILTER)?;
        filter.truncate(plen);
        let filter_blocks = FilterReader::parse(&filter)?.n_blocks();

        let framed = read_at(file, index_off, index_len + TRAILER_LEN as u64)?;
        let plen = check_trailer(&framed, BLOCK_INDEX)?;
        let (index, index_keys, handles) = parse_index(&framed[..plen], filter_off)?;
        drop(framed);
        let fence = FenceIndex::build(&IndexKeys {
            index: &index,
            keys: &index_keys,
        });
        Ok(Parts {
            filter,
            filter_blocks,
            index,
            index_keys,
            handles,
            fence,
        })
    }

    fn into_table(
        self,
        file: FileSrc,
        number: u64,
        kernels: &'static Kernels,
        cache: Option<SharedCache>,
    ) -> Table {
        Table {
            file,
            number,
            cache,
            kernels,
            filter: self.filter,
            filter_blocks: self.filter_blocks,
            index: self.index,
            index_keys: self.index_keys,
            handles: handles::Handles::new(self.handles),
            fence: self.fence,
            front: AtomicU32::new(0),
            used: AtomicBool::new(false),
            charge: None,
        }
    }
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
        Self::open_inner(fs, path, number, kernels, None, None)
    }

    /// As `open`, reading data blocks through `cache` (slice 012). Index
    /// and filter blocks stay in the table, outside the cache. With a
    /// `ledger`, the table's metadata is charged to it while the table
    /// lives (slice 028).
    pub(crate) fn open_cached(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        cache: Option<SharedCache>,
        ledger: Option<&Arc<Ledger>>,
    ) -> Result<Arc<Table>> {
        Self::open_inner(fs, path, number, gluon_simd::kernels(), cache, ledger)
    }

    fn open_inner(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        kernels: &'static Kernels,
        cache: Option<SharedCache>,
        ledger: Option<&Arc<Ledger>>,
    ) -> Result<Arc<Table>> {
        let file = fs.open(path)?;
        let parts = Parts::read(&*file, path, number, |_| {})?;
        let mut table = parts.into_table(FileSrc::Fixed(file), number, kernels, cache);
        if let Some(l) = ledger {
            let mut charge = MetaCharge::new(l, None);
            charge.set(table.metadata_bytes() as u64);
            table.charge = Some(charge);
        }
        Ok(Arc::new(table))
    }

    /// Loads table `number` into `cache` (slice 029): opens its file within
    /// `max_open_files`, reads and verifies the footer, the filter and the
    /// index, and charges the metadata, making room in the share before
    /// the filter and index are read (an estimate from the footer, then
    /// the exact bytes). The file stays open in the table's slot until the
    /// cache closes it.
    pub(crate) fn load(cache: &Arc<TableCache>, number: u64) -> Result<Table> {
        let path = table_path(cache.dir(), number);
        let slot = FileSlot::new(number);
        let file = cache.open_file(&slot)?;
        let mut charge = MetaCharge::in_cache(cache);
        let parts = Parts::read(file.file(), &path, number, |est| charge.set(est));
        drop(file);
        // The file goes idle: wake an opener waiting for one.
        cache.read_done();
        let parts = parts?;
        let mut table = parts.into_table(
            FileSrc::Cached {
                slot,
                cache: Arc::clone(cache),
            },
            number,
            gluon_simd::kernels(),
            cache.block_cache(),
        );
        charge.set(table.metadata_bytes() as u64);
        table.charge = Some(charge);
        Ok(table)
    }

    /// Runs `read` on the table's file (slice 029): opened by the table
    /// cache if it is closed, and held only for the read.
    #[inline]
    fn read_file<R>(
        &self,
        read: impl FnOnce(&dyn ReadableFile) -> std::io::Result<R>,
    ) -> Result<R> {
        match &self.file {
            FileSrc::Fixed(f) => read(&**f).map_err(Error::from),
            FileSrc::Cached { slot, cache } => slot.read(cache, read),
        }
    }

    /// Sets the table cache's reference bit, if clear (slice 029).
    #[inline]
    pub(crate) fn touch(&self) {
        if !self.used.load(AtomicOrdering::Relaxed) {
            self.used.store(true, AtomicOrdering::Relaxed);
        }
    }

    /// Counts the table's metadata charge as pending eviction (slice 029
    /// review fix 1): it was evicted from its slot while held.
    pub(crate) fn mark_pending(&self) {
        if let Some(c) = &self.charge {
            c.mark_pending();
        }
    }

    /// Clears the reference bit; returns whether it was set.
    pub(crate) fn take_used(&self) -> bool {
        self.used.swap(false, AtomicOrdering::Relaxed)
    }

    fn handle_key(&self, h: &IndexKey) -> &[u8] {
        &self.index_keys[h.key_start..h.key_end]
    }

    // Guardrail G3: a point lookup is three separable steps, so a batch
    // pipeline can run each step across many keys.
    //   1. resolve a key to a block position: in-memory fence, no I/O;
    //   2. get the block by position: probe the cache by `(table number,
    //      position)`, and only on a miss read the handle and the block;
    //   3. search the block.
    // `get_hashed` composes them; the key hash is passed in.

    /// Handle of data block `i`, if the table has one. Counted as a handle
    /// read in debug builds (`testing::debug_handle_reads`).
    pub(crate) fn block_handle(&self, i: usize) -> Option<BlockHandle> {
        self.handles.get(i).map(|h| BlockHandle {
            index: i,
            offset: h.offset,
            len: h.len,
        })
    }

    /// Step 1 for a point lookup, as a handle (reads it): the block at
    /// [`Table::resolve_get_position`]. No I/O.
    #[cfg(test)]
    pub(crate) fn resolve_get(&self, key: &[u8], snapshot: Seq) -> Option<BlockHandle> {
        self.block_handle(self.resolve_get_position(key, snapshot))
    }

    /// Step 1 for a seek, as a handle (reads it): the block at
    /// [`Table::resolve_seek_position`]. No I/O.
    #[cfg(test)]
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

    /// Reads the block at `h`, into `spare` if the file can reuse it
    /// (iterators pass the last block's buffer). One
    /// `ReadableFile::read_block` call: the block stays in the buffer the
    /// file read it into (slice 015); only [`Table::fill`] turns it into a
    /// cached block, when it enters the cache (slices 021 and 024).
    fn read_block_with(&self, h: BlockHandle, spare: Option<BlockBuf>) -> Result<DataBlock> {
        let framed = h.len as usize + TRAILER_LEN;
        let mut buf = self.read_file(|f| f.read_block(h.offset, framed, spare))?;
        let plen = check_trailer(&buf, BLOCK_DATA)?;
        buf.truncate(plen);
        let layout = BlockLayout::parse(&buf)?;
        Ok(DataBlock {
            bytes: BlockBytes::Read(buf),
            layout,
        })
    }

    /// Reads, verifies and parses the data block at `h`. Bypasses the
    /// cache.
    pub(crate) fn read_block(&self, h: BlockHandle) -> Result<DataBlock> {
        self.read_block_with(h, None)
    }

    /// The cached block at position `i`, if the store has a cache and it
    /// holds the block: no handle read, no `Fs` call, no checksum, no
    /// parse.
    #[inline]
    fn cached_at(&self, i: usize) -> Option<CachedBlock> {
        self.cache.as_ref()?.get(self.number, i as u64)
    }

    /// Caches `block`, the verified block at position `i`, and returns it
    /// as cached: the caller uses the same allocation, so an exact read is
    /// cached with no copy and no allocation, and an oversized one with one
    /// copy (see [`CachedBlock`]). With no cache, or if the copy's
    /// allocation fails, it returns `block` as read.
    fn fill(&self, i: usize, block: DataBlock) -> Result<DataBlock> {
        let Some(c) = &self.cache else {
            return Ok(block);
        };
        let DataBlock { bytes, layout } = block;
        let buf = match bytes {
            BlockBytes::Read(buf) => buf,
            cached @ BlockBytes::Cached(_) => {
                return Ok(DataBlock {
                    bytes: cached,
                    layout,
                });
            }
        };
        match CachedBlock::new(buf) {
            Ok((b, charge)) => {
                self.note_front(layout.front_len());
                c.insert(self.number, i as u64, b.clone(), charge);
                Ok(DataBlock {
                    bytes: BlockBytes::Cached(b),
                    layout,
                })
            }
            Err(Some(buf)) => Ok(DataBlock {
                bytes: BlockBytes::Read(buf),
                layout,
            }),
            Err(None) => Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "caching a data block",
            ))),
        }
    }

    /// Raises the front-region hint to `front` (capped), if it is larger.
    fn note_front(&self, front: usize) {
        let front = front.min(FRONT_MAX) as u32;
        if front > self.front.load(AtomicOrdering::Relaxed) {
            self.front.fetch_max(front, AtomicOrdering::Relaxed);
        }
    }

    /// A point read's cache hit: prefetches the block's front region (the
    /// header and hints, the groups the rank reads, their tags, and the
    /// columns and key heap the compare reads), then reads its layout back
    /// from the header (slice 024, requirement 3). The first burst is the
    /// table's front-region hint, all issued at once, so these lines arrive
    /// in one miss time; a block whose front region is longer than the
    /// hint gets the rest once its header is read.
    #[inline]
    fn hit(&self, b: CachedBlock) -> Result<DataBlock> {
        let on = prefetch_on();
        let hinted = (self.front.load(AtomicOrdering::Relaxed) as usize).max(LINE);
        if on {
            prefetch_span(&b.0, 0, hinted);
        }
        let block = DataBlock::from_cached(b)?;
        let front = block.layout.front_len().min(FRONT_MAX);
        if on && front > hinted {
            prefetch_span(block.payload(), hinted, front);
        }
        Ok(block)
    }

    /// Step 2: the data block at position `i`, through the block cache
    /// (slices 012 and 024): probe the cache by `(table number, i)`, with
    /// no handle read; on a miss read the block's handle, then read, verify
    /// and parse the block, and cache it if `fill`. A block that fails
    /// verification is an error and is not cached. An `i` at or past
    /// [`Table::block_count`] is an error that reads and caches nothing.
    pub(crate) fn block_at(&self, i: usize, fill: bool) -> Result<DataBlock> {
        if i >= self.block_count() {
            return Err(Error::InvalidArgument(format!(
                "data block {i} of a table of {} blocks",
                self.block_count()
            )));
        }
        if let Some(b) = self.cached_at(i) {
            return self.hit(b);
        }
        let Some(h) = self.block_handle(i) else {
            return Err(Error::InvalidArgument(format!("data block {i}")));
        };
        let b = self.read_block(h)?;
        if fill { self.fill(i, b) } else { Ok(b) }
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
    /// then reads at most one block (see [`Table::resolve_get_position`]).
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
        let i = self.resolve_get_position(key, snapshot);
        if i >= self.block_count() {
            return Ok(None);
        }
        // A point read fills the cache.
        let block = self.block_at(i, true)?;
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

    /// Step 1 for a point lookup: the position of the only block that can
    /// hold the newest version of `key` visible at `snapshot`, or
    /// `block_count()` if none. The index holds each block's last internal
    /// key, so it is the first block whose last `(key, seq)` is at or above
    /// `(key, snapshot)` in internal order, even when the key's versions
    /// span blocks (E-B4): every earlier block ends below it, and that
    /// block's last entry is at or above it. No I/O, and no handle read.
    ///
    /// The search goes through the fence index (slice 017), which equals
    /// `partition_point` of `cmp_internal(index key, key, snapshot) ==
    /// Less` over the index.
    pub fn resolve_get_position(&self, key: &[u8], snapshot: Seq) -> usize {
        self.fence
            .search_get(&self.index_keys(), key, snapshot, self.kernels)
    }

    /// Step 1 for a seek: the position of the block holding the first entry
    /// whose user key is `>= key`, or `block_count()` if none. Every earlier
    /// block ends below `key`. No I/O; through the fence index (slice 017).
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
        size_of::<IndexKey>() * self.index.capacity()
            + self.handles.memory_bytes()
            + self.index_keys.capacity()
            + self.fence.memory_bytes()
    }

    /// Bytes of memory the open table holds (slice 028, the metadata
    /// share): the filter payload, [`Table::index_memory_bytes`] (the
    /// index keys, the handles and the fence) and [`TABLE_OVERHEAD`].
    pub fn metadata_bytes(&self) -> usize {
        self.filter.len() + self.index_memory_bytes() + TABLE_OVERHEAD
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
fn parse_index(payload: &[u8], data_end: u64) -> Result<(Vec<IndexKey>, Vec<u8>, Vec<Handle>)> {
    let mut r = Reader::new(payload);
    let mut index: Vec<IndexKey> = Vec::new();
    let mut keys: Vec<u8> = Vec::new();
    let mut handles: Vec<Handle> = Vec::new();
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
        index.push(IndexKey {
            key_start,
            key_end: keys.len(),
            seq,
        });
        handles.push(Handle { offset, len });
    }
    if index.is_empty() {
        return Err(Error::corruption("table index: no data blocks"));
    }
    if expect_off != data_end {
        return Err(Error::corruption(
            "table index: data blocks do not end at the filter",
        ));
    }
    Ok((index, keys, handles))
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
/// cached (slice 012, requirement 4). The cache is probed by the block's
/// position, as a point read probes it, so a hit reads no handle (slice
/// 024).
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
    cur: Option<DataBlock>,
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
            && let BlockBytes::Read(buf) = b.bytes
        {
            self.spare = Some(buf);
        }
    }

    /// The block at position `i` (below `block_count()`), from the cache,
    /// with no handle read, or read (and cached if `fill`).
    fn load(&mut self, i: usize) -> Result<DataBlock> {
        if let Some(b) = self.table.cached_at(i) {
            return DataBlock::from_cached(b);
        }
        let Some(h) = self.table.block_handle(i) else {
            return Err(Error::InvalidArgument(format!("data block {i}")));
        };
        let spare = if self.fills() {
            None
        } else {
            self.spare.take()
        };
        let t = &self.table;
        let b = t.read_block_with(h, spare)?;
        if self.fill { t.fill(i, b) } else { Ok(b) }
    }

    /// Positions the iterator so that the next step reaches the first
    /// entry whose user key is `>= key`. No entry is current until then.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        self.release();
        self.pos = 0;
        self.valid = false;
        let n = self.table.block_count();
        let i = self.table.resolve_seek_position(key);
        if i >= n {
            self.next_block = n;
        } else {
            self.next_block = i;
            let b = self.load(i)?;
            self.pos = b.reader(self.table.kernels).seek(key)?;
            self.cur = Some(b);
            self.block_no += 1;
            self.next_block = i + 1;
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
            if self.next_block >= self.table.block_count() {
                return Ok(false);
            }
            let b = self.load(self.next_block)?;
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
            .as_ref()
            .and_then(|b| b.payload().get(self.value.clone()))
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
        Table::open_cached(
            fs,
            path,
            number,
            Some(Arc::new(BlockCache::new(capacity))),
            None,
        )
    }

    /// As [`open_with_cache`], using `kernels` for every search (lab spike
    /// P4: the cached `GB1` get at a forced SIMD level).
    pub fn open_with_cache_and_kernels(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        capacity: u64,
        kernels: &'static gluon_simd::Kernels,
    ) -> Result<Arc<Table>> {
        Table::open_inner(
            fs,
            path,
            number,
            kernels,
            Some(Arc::new(BlockCache::new(capacity))),
            None,
        )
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
        #[cfg(debug_assertions)]
        {
            Some(super::HANDLE_READS.with(std::cell::Cell::get))
        }
        #[cfg(not(debug_assertions))]
        {
            None
        }
    }

    /// Calls to `gluon_simd::prefetch_read` the table read path made on the
    /// calling thread so far, in debug builds; `None` in release builds
    /// (slice 024, requirement 3). Always 0 more while prefetch is off.
    pub fn debug_prefetches() -> Option<u64> {
        #[cfg(debug_assertions)]
        {
            Some(super::PREFETCHES.with(std::cell::Cell::get))
        }
        #[cfg(not(debug_assertions))]
        {
            None
        }
    }

    /// Whether the read path prefetches in this process: `false` when
    /// `GLUON_PREFETCH=0`, `true` otherwise (slice 024, requirement 3).
    pub fn prefetch_enabled() -> bool {
        super::prefetch_on()
    }

    /// Data block `index` of `table`, through the block lookup path of a
    /// point read (slice 024, requirement 1): the table's cache, if any, is
    /// probed by `(table number, index)`; on a miss the block's handle is
    /// read, and the block is read, verified and cached. Returns the
    /// block's payload length. An `index` at or past `block_count()` is an
    /// error, never a panic, and reads and caches nothing.
    pub fn block_payload_len(table: &Table, index: usize) -> Result<u64> {
        table
            .block_at(index, true)
            .map(|b| b.payload().len() as u64)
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

    /// Review L3: every read of a block's handle is counted, and only the
    /// reads a miss needs happen. Point reads and scans over a cached
    /// table: a miss reads exactly one handle, a hit none, and a lookup
    /// past the end none. (`Handles` keeps the handles private to a module
    /// whose only element accessor counts, so a new uncounted read does not
    /// compile.)
    #[cfg(debug_assertions)]
    #[test]
    fn every_handle_read_is_counted_and_only_misses_read() {
        let reads = || testing::debug_handle_reads().unwrap();
        let fs = fs();
        let path = Path::new("db/12.gtb");
        let o = TableOptions {
            block_bytes: 256,
            ..TableOptions::default()
        };
        let mut b = TableBuilder::new(&fs, path, 12, o).unwrap();
        for k in 0..300u32 {
            let key = format!("key{k:04}").into_bytes();
            b.add(&key, 1, Kind::Value, &key).unwrap();
        }
        b.finish().unwrap();
        let t = testing::open_with_cache(&fs, path, 12, 8 << 20).unwrap();
        let n = t.block_count();
        assert!(n > 10, "premise: {n} blocks");
        for i in 0..n {
            let (k, s) = t.index_entry(i).map(|(k, s)| (k.to_vec(), s)).unwrap();
            let r0 = reads();
            assert!(t.get(&k, s).unwrap().is_some());
            assert_eq!(reads() - r0, 1, "block {i}: a miss reads one handle");
            let r0 = reads();
            assert!(t.get(&k, s).unwrap().is_some());
            assert_eq!(reads() - r0, 0, "block {i}: a hit reads none");
        }
        let r0 = reads();
        let mut it = t.iter();
        let mut count = 0;
        while it.next().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, 300);
        for bad in [n, n + 1, usize::MAX] {
            assert!(t.block_at(bad, true).is_err());
        }
        assert_eq!(reads() - r0, 0, "a cached scan and bad indexes read none");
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
