//! Table version 2: page groups, large region, `GF2` filter pages, index tree and footer (slice 038).
//!
//! # The object (design 03 §1.5, design 04 §1.6)
//!
//! ```text
//! [ group region: group 0 ... group G-1 ][ large region ][ window pages: none ]
//! [ filter pages, plane by plane ][ index pages: level 0, level 1, ..., root ][ footer page ]
//! ```
//!
//! Every section is whole 4 KiB pages; logical page *p* is file bytes
//! `4096 p .. 4096 (p + 1)`. The file name is unchanged (`{n:016x}.gtb`);
//! nothing in the object refers to it.
//!
//! - **Group region and large region:** the bytes of `page::GroupBuilder`
//!   (slice 034) for the same entries, writer numbers and identity.
//! - **Window pages (`GW1`):** reserved, never written. The footer's
//!   `window_first`, `window_pages` and `window_keys` are 0, and the filter
//!   section starts at `large_first + large_pages` (decision "G3 scope").
//! - **Filter pages (`GF2`, design 03 §5.3, `page_type` 3):** the writer
//!   emits one plane. `n_blocks = max(1, ceil(distinct_keys ×
//!   millibits_per_key / 256,000))` and every bit equals `GF1`'s for the
//!   same keys (`key_hash`, `SALT`, block `((h >> 32) × n_blocks) >> 32`).
//!   With `P` planes, a page holds `S = 126 P` slots of `32 / P` bytes from
//!   `0x20`; plane *p*'s slot holds words `p × 8/P .. (p + 1) × 8/P` of its
//!   block, little-endian. Page *q* of plane *p* is logical page
//!   `filter_first + p × filter_pages_per_plane + q`, with `first_block =
//!   q S` and `slots = min(S, n_blocks − first_block)`. Header: `0x00`
//!   layout 2, `0x01` hash 1, `0x02` planes, `0x03` plane, `0x04` n_blocks,
//!   `0x08` first_block, `0x0C` slots; everything else up to `0xFE8` zero.
//!   Readers accept 1, 2 and 4 planes.
//! - **Index pages (`page_type` 2):** see [`crate::page::index`]. Level 0
//!   has one entry per key page with the 2-byte value `[run, front]`.
//! - **Footer (`page_type` 6, the last page):** design 03 §1.5 with design
//!   04 §1.6's fields; see [`Footer`] for every offset.
//!
//! # Writing
//!
//! [`Table2Builder`] streams the group region to a [`PageSink`] in runs of
//! at least [`DRAIN_PAGES`] closed pages, one `append_pages` call per run
//! (its memory does not grow with the group region). The large values, the
//! filter hashes and the index entries are buffered and charged to the
//! caller's [`BuildCharge`]; `finish` appends the large region, filter,
//! index and footer, then calls [`PageSink::finish`]. A compaction's and a
//! flush's large values are not buffered (slice MEM-2): the builder keeps a
//! reference to each, and `finish` copies them from the input tables or the
//! memtable, at most 1 MiB at a time.
//!
//! # Reading
//!
//! [`Table2::open`] makes exactly two reads: the footer page, then the
//! pages `[filter_first, footer)`. It verifies every page it reads, keeps
//! the filter planes, and builds the resident index level 0 from the
//! verification pass of its pages (each key as K4 stitches it, by K13),
//! then the fence over it (the `FenceKeys` path of slice 017, SIMD).
//!
//! A lookup is: the fence names a key page ([`GroupLoc`]); the key page is
//! read and verified once (K1 and K4, and against its level 0 entry) and
//! inserted in a [`Table2Cache`] (the engine's page cache, or the test
//! [`PageCache`]) as a [`CachedPage`] that carries its derived layout; a
//! hit attaches that layout (no checksum, no K4, no header read); K2/K3
//! find the entry; its value is a [`ValueLoc`] (inline, a range of the
//! group's run, or a large extent). [`Table2::get_value`] returns the entry
//! and copies its value in one pass over the key page.
//!
//! **The cold `get` (slice 044a, design 04 §3.2).** [`Table2::get_value_gap`]
//! reads at the reader gap `g` (`crate::pipeline::point`): a key page that
//! misses is read with its group's whole run when the run is at most
//! `min(g + 1, 63)` pages (one read, up to the last run page not cached),
//! else alone; a run value's missing pages are read in clusters at gap
//! `g`, one read each. Each page the operation needs is verified once and
//! admitted; every other page a read moved is read-through (not verified,
//! not admitted, never charged). A cached key page gets P2, the value P3
//! (design 04 §3.1). [`Table2::get`] needs no value and reads key pages
//! alone.
//!
//! **Shells (slice 050).** A table the engine holds as a shell keeps only
//! its footer and its root index page (`Table2::read_tail` reads and
//! verifies both in one 8 KiB read). A lookup on a shell probes the filter
//! page its hash needs, then descends from the root, each index page
//! through the cache (`MetaClass`, admitted `Meta`; a miss reads the one
//! page and verifies it whole, at its expected level), checking the path:
//! a child's last entry is its parent's separator, its first entry follows
//! the separator before, the key page is where level 0's running sum puts
//! it, and the key page agrees with its level 0 entry. A version chain that
//! goes on past a level 0 page continues on the next one, checked against
//! the page before. Pages a walk read are admitted only once it succeeds.
//! A scan on a shell descends to its first key page and crosses level 0
//! pages the same way; it never loads the region.
//!
//! The iterator reads through a cache ([`Table2::iter_cached`]) or the
//! file ([`Table2::iter`]); on a miss it reads ahead into one reused
//! buffer: through a cache, adaptively (one group, then doubling up to
//! [`READAHEAD_PAGES`] pages, slice 041), verifying and caching only the
//! groups the scan reaches; from the file, [`READAHEAD_PAGES`] pages per
//! read from the first.
//!
//! **Admission (slice 043, design 04 §2.4).** Every insert states a
//! [`Priority`] ([`Table2Cache::insert_with`]): a key page a point read
//! loaded whose group has run pages is `Protected` (a key page with none
//! `Normal`), a key page a scan read `Normal` whatever its runs (slice
//! 062), a run page a point read needed `Normal`, and a run page a scan
//! read `Low` (a scan admits every run page of each group it reaches). A point miss verifies
//! and admits only the key page and the run pages holding the value; the
//! other pages of a whole-group read are read-through (slice 044a).
//! Compaction and `fill_cache = false` read with no cache (`Bypass`).
//!
//! # Choices the spec left open (slice 038)
//!
//! - `open` verifies the whole index tree once, top down: each level's
//!   pages tile the level below (`aux` is the running sum of `n`), every
//!   separator above level 0 equals its child's last entry, `CONT_PREV`
//!   and `CONT_NEXT` link the pages of a level and entries stay in internal
//!   order across them, level 0 tiles the group region, and the levels are
//!   contiguous from `index_first` to the root. So the fence and tree
//!   descent agree on every table `open` accepts. The level 0 `run` and
//!   `front` bytes are checked against each key page when it is read.
//! - The footer's `tcp_len` must equal the common prefix of `smallest` and
//!   `largest`, `largest` must equal index level 0's last separator, and
//!   `key_pages ≤ entries ≤ 256 × key_pages`, `1 ≤ distinct_keys ≤
//!   entries`, `tombstones ≤ entries`, `raw_key_bytes ≤ entries × 1,024`.
//! - The cache-hit path and the iterator count no page check; open counts
//!   one per page it verifies (footer, filter, index).

use std::borrow::{Borrow, BorrowMut};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use gluon_simd::Kernels;

use crate::cache::Priority;
use crate::error::{Error, Result, Unknown};
use crate::fence::{FenceIndex, FenceKeys};
use crate::filter::SALT;
use crate::fs::{BlockBuf, Fs, ReadableFile, WritableFile};
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, Seq, key_hash, tag};
use crate::page::index::IndexContext;
use crate::page::{
    BuildError, Canary, DIR_ENTRIES, FullMeta, GroupBuilder, INLINE_LIMIT, KeyCollect, KeyPageView,
    KeyRef, LARGE_VALUE_MAX, LargeInput, LargeSource, MAX_DICTS, MAX_ENTRIES, MAX_RUN_PAGES,
    PageEntry, RUN_VALUE_MAX, SEGMENT_SIZE, ViewMeta, count_check, planted, read_large,
};
use crate::pipeline::point::{
    DEFAULT_READ_GAP_PAGES, FrameArena, MAX_READ_GAP_PAGES, MAX_READ_PAGES, MAX_VALUE_PAGES, Point,
    ReadScratch, VALUE_PREFETCH_BYTES, burst_cap, count_copy, next_cluster, prefetch_lines,
    prefetch_on, recycle, recycle_into, take_frame, whole_group,
};
use crate::range_del::{FragList, FragListBuilder};
use gluon_sys::{AlignedBuf, PageFrame};

pub use crate::page::{
    BuilderConfig, Cutoffs, GroupRef, LargeRef, ObjectIdentity, PAGE_SIZE, PageBuf, TableContext,
    ValueKind, ValueLoc,
};

/// `page_type` of a `GF2` filter page (design 03 §1.2).
pub const PAGE_TYPE_FILTER: u8 = 3;
/// `page_type` of a `GW1` window page: reserved, never written.
pub const PAGE_TYPE_WINDOW: u8 = 4;
/// `page_type` of the footer page.
pub const PAGE_TYPE_FOOTER: u8 = 6;
/// The footer's magic.
pub const FOOTER_MAGIC: [u8; 8] = *b"GLUONTB2";
/// The footer's `version`.
pub const TABLE_VERSION: u32 = 2;
/// `GF2` slots per page per plane: a page holds `126 × planes` slots.
pub const FILTER_SLOTS_PER_PLANE: u32 = 126;
/// Filter density by default: 11 bits per key, as `GF1` (slice 051, B1:
/// 10 bits gave 1.27% false positives). Stored per table
/// (`F_FILTER_MILLIBITS`), so tables written before keep their density.
pub const DEFAULT_FILTER_MILLIBITS_PER_KEY: u32 = 11_000;

/// Writer options that change a table's bytes: the five writer numbers of
/// design 04 §1.4 and the filter density.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table2Options {
    pub groups: BuilderConfig,
    /// Filter density in thousandths of a bit per distinct user key.
    pub filter_millibits_per_key: u32,
}

impl Default for Table2Options {
    fn default() -> Self {
        // The `Density10Bits` canary (slice 051): the default before B1.
        let filter_millibits_per_key =
            if crate::entry_cache::planted(crate::entry_cache::Canary::Density10Bits) {
                10_000
            } else {
                DEFAULT_FILTER_MILLIBITS_PER_KEY
            };
        Table2Options {
            groups: BuilderConfig::default(),
            filter_millibits_per_key,
        }
    }
}

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("table v2: {}", msg.into()))
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("table v2: {}", msg.into()))
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le64(b: &[u8], at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A page of zeros: the right-hand side of the zero checks.
static ZEROS: PageBuf = [0u8; PAGE_SIZE];

/// Whether `b` (at most a page) is all zero, by the kernels' `mismatch`.
fn zero(k: &Kernels, b: &[u8]) -> bool {
    match ZEROS.get(..b.len()) {
        Some(z) => k.mismatch(b, z) == b.len(),
        None => b.iter().all(|&x| x == 0),
    }
}

// ───────────────────────────── trailer ─────────────────────────────

const T_OBJECT_ID: usize = 0xFE8;
const T_PAGE_NO: usize = 0xFF0;
const T_PAGE_TYPE: usize = 0xFF4;
const T_CODEC: usize = 0xFF5;
const T_RESERVED: usize = 0xFF6;
const T_CHECKSUM: usize = 0xFF8;
/// End of a page's payload: the trailer starts here.
const PAYLOAD_END: usize = 0xFE8;

/// Writes the common trailer (design 03 §1.2) and the object-seeded
/// checksum, by K1 at 4,088 bytes.
fn seal(b: &mut PageBuf, object_id: u64, page_no: u32, page_type: u8, seed: u64, k: &Kernels) {
    put64(b, T_OBJECT_ID, object_id);
    put32(b, T_PAGE_NO, page_no);
    b[T_PAGE_TYPE] = page_type;
    b[T_CODEC] = 0;
    put16(b, T_RESERVED, 0);
    let sum = match b.first_chunk::<T_CHECKSUM>() {
        Some(sealed) => k.xxh3_4088(sealed, seed),
        None => 0,
    };
    put64(b, T_CHECKSUM, sum);
}

/// Verifies the common trailer: the checksum under `seed` (K1), then
/// `object_id`, `page_no`, `page_type`, codec and reserved. Counts one page
/// check.
fn check_trailer(
    b: &PageBuf,
    seed: u64,
    object_id: u64,
    page_no: u32,
    page_type: u8,
    what: &str,
    k: &Kernels,
) -> Result<()> {
    count_check();
    let sum = match b.first_chunk::<T_CHECKSUM>() {
        Some(sealed) => k.xxh3_4088(sealed, seed),
        None => return Err(corrupt(format!("{what} at {page_no}: short page"))),
    };
    if sum != le64(b, T_CHECKSUM) {
        return Err(corrupt(format!("{what} at {page_no}: checksum mismatch")));
    }
    if le64(b, T_OBJECT_ID) != object_id {
        return Err(corrupt(format!("{what} at {page_no}: wrong object_id")));
    }
    if le32(b, T_PAGE_NO) != page_no {
        return Err(corrupt(format!("{what} at {page_no}: wrong page_no")));
    }
    if b[T_PAGE_TYPE] != page_type {
        return Err(corrupt(format!(
            "{what} at {page_no}: page_type {} is not {page_type}",
            b[T_PAGE_TYPE]
        )));
    }
    if b[T_CODEC] != 0 || le16(b, T_RESERVED) != 0 {
        return Err(corrupt(format!(
            "{what} at {page_no}: codec or reserved non-zero"
        )));
    }
    Ok(())
}

// ───────────────────────────── footer ─────────────────────────────

/// The decoded footer page (design 03 §1.5 and design 04 §1.6). Offsets:
///
/// ```text
/// 0x00 [8] magic "GLUONTB2"   0x08 u32 version = 2   0x0C u32 flags = 0
/// 0x10 u64 object_id          0x18 u64 nonce          0x20 [16] store_uuid
/// 0x30 u32 origin_shard       0x34 u32 key_pages      0x38 u32 group_pages
/// 0x3C u32 large_first        0x40 u32 large_pages    0x44 u32 window_first = 0
/// 0x48 u32 window_pages = 0   0x4C u32 window_keys = 0
/// 0x50 u32 filter_first       0x54 u32 filter_pages_per_plane
/// 0x58 u32 filter_blocks      0x5C u32 filter_millibits_per_key
/// 0x60 u8 filter_planes   0x61 u8 filter_hash = 1   0x62 u8 index_levels   0x63 u8 0
/// 0x64 u32 index_first        0x68 u32 index_pages    0x6C u32 index_root
/// 0x70 u64 entries            0x78 u64 distinct_keys  0x80 u64 tombstones
/// 0x88 u64 min_seq            0x90 u64 max_seq
/// 0x98 u64 raw_key_bytes      0xA0 u64 raw_value_bytes
/// 0xA8 u16 smallest_len       0xAA u16 largest_len    0xAC u16 tcp_len    0xAE u16 0
/// 0xB0 u64 run_value_bytes    0xB8 u64 large_value_bytes
/// 0xC0 u16 inline_max (C)     0xC2 u16 old_inline_max (O)
/// 0x100 smallest key, 0x500 largest key; every other byte up to 0xFE8 zero
/// trailer: page_type 6, page_no = the object's last page
/// ```
///
/// Values the writer gives: `entries`, `tombstones`, `raw_key_bytes` (the
/// sum of every entry's key length) and `raw_value_bytes` (the sum of every
/// value's length) count entries; `distinct_keys` counts user keys;
/// `smallest` and `largest` are the first and last user keys; `tcp_len` is
/// their common prefix length; `run_value_bytes` and `large_value_bytes`
/// sum the lengths of the `RunValue`s and `LargeValue`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Footer {
    pub object_id: u64,
    pub nonce: u64,
    pub store_uuid: [u8; 16],
    pub origin_shard: u32,
    pub key_pages: u32,
    pub group_pages: u32,
    pub large_first: u32,
    pub large_pages: u32,
    pub filter_first: u32,
    pub filter_pages_per_plane: u32,
    pub filter_blocks: u32,
    pub filter_millibits_per_key: u32,
    pub filter_planes: u8,
    pub index_levels: u8,
    pub index_first: u32,
    pub index_pages: u32,
    pub index_root: u32,
    pub entries: u64,
    pub distinct_keys: u64,
    pub tombstones: u64,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub raw_key_bytes: u64,
    pub raw_value_bytes: u64,
    pub tcp_len: u16,
    pub run_value_bytes: u64,
    pub large_value_bytes: u64,
    pub inline_max: u16,
    pub old_inline_max: u16,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    /// Slice 049a (design 05 §2.2): `Some` exactly when flag bit 0
    /// `HAS_RANGE_DELS` is set.
    pub rd: Option<FooterRd>,
    /// IL2 (design 06 §I.2.5): `ilv_map_pages`, the `u32` at `0xF4`: the
    /// get map's pages. Non-zero exactly when flag bit 1 `ILV_TABLE` is set
    /// (P2: with the bit, `1 <= ilv_map_pages <= key_pages`; without it,
    /// 0), so a parsed footer's `ILV_TABLE` is `ilv_map_pages > 0`, and a
    /// footer with 0 encodes byte-identical to a runs table's.
    pub ilv_map_pages: u32,
    /// Slice CB (C5, design 06 §3.3): the codec fields and the dictionary
    /// directory. All zero (`FooterCodec::default()`) on a table written
    /// with codec 0 everywhere, whose footer is then byte-identical to
    /// today's (F10).
    pub codec: FooterCodec,
}

/// Slice CB (C5, design 06 §3.3 with §I.8's amendment): the footer's codec
/// fields. `0xE8` `dict_first`, `0xEC` `dict_pages`, `0xF0` `dict_count`
/// (the directory's length), `0xF1` `codec_mask`, `0xF2..0xF4` zero (`0xF4`
/// is IL2's `ilv_map_pages`), `0xF8` `packed_raw_bytes`, and from `0x900`
/// the directory, `dict_count × { u64 dict_id, u32 first, u32 len }`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FooterCodec {
    /// `group_pages + large_pages` when `dict_pages > 0`, else 0 (F12).
    pub dict_first: u32,
    /// Pages of the dictionary region, at most 128 (F11).
    pub dict_pages: u32,
    /// Bit 1 set exactly when some key page has trailer codec 1; other
    /// bits 0 (F1, F10).
    pub codec_mask: u8,
    /// The sum of `raw_len` over every packed entry (kinds 2 and 5); 0
    /// when `codec_mask` is 0 (F10, F16).
    pub packed_raw_bytes: u64,
    /// The directory: entry `i` is slot `i + 1`. At most 8 (F11, F13).
    pub dicts: Vec<DictEntry>,
}

impl FooterCodec {
    /// The codec fields a key page is checked against at page-in (F1, F4):
    /// [`crate::page::CodecContext::NONE`] on a codec-0 table, at the cost
    /// of one test (the rest is out of line).
    #[inline]
    pub fn context(&self) -> crate::page::CodecContext {
        if self.codec_mask == 0 && self.dicts.is_empty() {
            return crate::page::CodecContext::NONE;
        }
        self.context_slow()
    }

    #[inline(never)]
    fn context_slow(&self) -> crate::page::CodecContext {
        let mut c = crate::page::CodecContext::NONE;
        c.codec_mask = self.codec_mask;
        // `parse_footer` bounds the directory by 8 (F11).
        c.dict_count = self.dicts.len().min(MAX_DICTS) as u8;
        for (id, d) in c.dict_ids.iter_mut().zip(&self.dicts) {
            *id = d.dict_id;
        }
        c
    }
}

/// Slice CB (C5, design 06 §3.3): one entry of the footer's dictionary
/// directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictEntry {
    /// XXH3-64 of the dictionary's `len` bytes, seed `SEED_FILE` (F14).
    pub dict_id: u64,
    /// Its first page, relative to the region's first page (F13).
    pub first: u32,
    /// Its length in bytes, `1..=65,535` (F13).
    pub len: u32,
}

/// Slice CC (IL9+IL10 minor 3): whether page `b`'s trailer names it page
/// `page_no` of object `object_id` with type `page_type`, whatever its
/// checksum says (repair tells a damaged key page from a value page,
/// which has no trailer, by it).
pub(crate) fn trailer_names(b: &PageBuf, object_id: u64, page_no: u32, page_type: u8) -> bool {
    le64(b, T_OBJECT_ID) == object_id
        && le32(b, T_PAGE_NO) == page_no
        && b[T_PAGE_TYPE] == page_type
}

/// Slice CC (F14, design 06 §3.3): a dictionary's pages `buf` (whole pages
/// from its first) against its directory entry `d`: the bytes from its
/// `len` to its page boundary are zero, and XXH3-64(its `len` bytes,
/// `SEED_FILE`) is its `dict_id`. On a failure, the failing page relative
/// to the dictionary's first (the zero tail's page, or the first page for
/// a hash mismatch, which names no page) and why.
pub(crate) fn check_dict_bytes(
    buf: &[u8],
    d: &DictEntry,
    k: &Kernels,
) -> std::result::Result<(), (u32, &'static str)> {
    let len = d.len as usize;
    let (Some(bytes), Some(tail)) = (buf.get(..len), buf.get(len..)) else {
        return Err((0, "its pages are shorter than its len (F14)"));
    };
    if !zero(k, tail) {
        // The tail lies in the last page (F13 bounds `len` by 65,535).
        return Err((
            (len.saturating_sub(1) / PAGE_SIZE) as u32,
            "a non-zero byte past its len bytes (F14)",
        ));
    }
    if crate::coding::xxh3(bytes, crate::coding::SEED_FILE) != d.dict_id {
        return Err((0, "its bytes do not hash to its dict_id (F14)"));
    }
    Ok(())
}

/// Slice 049a: the footer's range-tombstone fields, `0xC4..0xE8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FooterRd {
    pub pages: u32,
    pub fragments: u32,
    pub seqs: u32,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub key_bytes: u64,
}

/// Slice 049a: `page_type` of a range-tombstone section page.
pub const PAGE_TYPE_RANGE_DEL: u8 = 9;

// ───────────────────────────── get map (IL2) ─────────────────────────────

/// IL2 (design 06 §I.2.4): `page_type` of a get-map page
/// (`PAGE_TYPE_ILV_MAP`).
pub const PAGE_TYPE_ILV_MAP: u8 = 10;
/// IL2 (§I.2.4, M2): the most record bytes one map page holds: `used` is
/// in `1..=4,064` (`0x008..0xFE8`).
pub const ILV_MAP_USED_MAX: usize = 4064;

/// IL2 (design 06 §I.2.4): one get-map record, one per key page, in
/// key-page order.
///
/// ```text
/// NoValue   n = 0x00                                     1 byte
/// Unlisted  n = 0xFF (the reader falls back, §I.3.1)     1 byte
/// Listed    n = 1..=254, then d (u8), then n x {tag u8, x u8}   2 + 2n bytes
/// ```
///
/// `pairs` are `(tag, x)` in first-seen entry order; `x` bit 7: a value
/// with this tag starts in the carried page; bits 0-6: the farthest own
/// page a value with this tag ends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IlvRecord {
    NoValue,
    Unlisted,
    Listed { d: u8, pairs: Vec<(u8, u8)> },
}

impl IlvRecord {
    /// Appends the record's bytes to `out`. `InvalidArgument` when a
    /// `Listed` record has no pair or more than 254.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            IlvRecord::NoValue => out.push(ILV_REC_NONE),
            IlvRecord::Unlisted => out.push(ILV_REC_UNLISTED),
            IlvRecord::Listed { d, pairs } => {
                let n = match u8::try_from(pairs.len()) {
                    Ok(n) if (1..ILV_REC_UNLISTED).contains(&n) => n,
                    _ => {
                        return Err(invalid(format!(
                            "a get-map record of {} pairs (1..=254)",
                            pairs.len()
                        )));
                    }
                };
                out.reserve(2 + 2 * pairs.len());
                out.push(n);
                out.push(*d);
                for &(t, x) in pairs {
                    out.push(t);
                    out.push(x);
                }
            }
        }
        Ok(())
    }

    /// Decodes the record at the start of `b`: the record and its length
    /// in bytes. `Corruption` when `b` is empty or the record is cut short
    /// (M3). Never a panic.
    pub fn decode(b: &[u8]) -> Result<(IlvRecord, usize)> {
        let len = ilv_record_len(b).ok_or_else(|| corrupt("get map: a record cut short"))?;
        let rec = match b.first().copied() {
            Some(ILV_REC_NONE) => IlvRecord::NoValue,
            Some(ILV_REC_UNLISTED) => IlvRecord::Unlisted,
            _ => {
                let body = b
                    .get(1..len)
                    .ok_or_else(|| corrupt("get map: a record cut short"))?;
                let (d, rest) = body
                    .split_first()
                    .ok_or_else(|| corrupt("get map: a record cut short"))?;
                let (pairs, _) = rest.as_chunks::<2>();
                IlvRecord::Listed {
                    d: *d,
                    pairs: pairs.iter().map(|p| (p[0], p[1])).collect(),
                }
            }
        };
        Ok((rec, len))
    }
}

/// `n` of a record with no out-of-line value.
const ILV_REC_NONE: u8 = 0x00;
/// `n` of a record not listed (more than 254 distinct tags).
const ILV_REC_UNLISTED: u8 = 0xFF;
/// A map page: `used` at 0, a zero `u32` at 4, the records from 8.
const ILV_MAP_USED: usize = 0x000;
const ILV_MAP_ZERO: usize = 0x004;
const ILV_MAP_DATA: usize = 0x008;
const _: () = assert!(ILV_MAP_DATA + ILV_MAP_USED_MAX == PAYLOAD_END);
/// Design 06 §I.2.2 (`ILV_BACK_MAX`, `page::layout`'s): the format bound
/// on a record's `d` (M5).
const ILV_BACK_MAX: u8 = 16;

/// The length of the record at the start of `b` (`1` for `0x00` and
/// `0xFF`, else `2 + 2n`), or `None` when `b` is empty or the record is
/// cut short (M3).
#[inline]
fn ilv_record_len(b: &[u8]) -> Option<usize> {
    let len = match *b.first()? {
        ILV_REC_NONE | ILV_REC_UNLISTED => 1,
        n => 2 + 2 * usize::from(n),
    };
    (len <= b.len()).then_some(len)
}

/// IL2 (§I.2.4, §I.4.2): packs `records` (the records' bytes, back to
/// back, in key-page order) into map pages, greedily: a record goes into
/// the current page when it fits in its 4,064 bytes, else into a new page.
/// Page `i` is logical page `first_page + i`, sealed under `identity`
/// (`page_type` 10, codec 0). `InvalidArgument` when `records` does not
/// split into whole records.
pub fn encode_ilv_map(
    records: &[u8],
    first_page: u32,
    identity: &ObjectIdentity,
) -> Result<Vec<PageBuf>> {
    let k = gluon_simd::kernels();
    let seed = identity.seed();
    let mut out: Vec<PageBuf> = Vec::new();
    // The open page's `used`.
    let mut used = ILV_MAP_USED_MAX;
    let mut at = 0;
    while at < records.len() {
        let len = records
            .get(at..)
            .and_then(ilv_record_len)
            .ok_or_else(|| invalid("get map: the records end in a cut record"))?;
        if used + len > ILV_MAP_USED_MAX {
            if let Some(b) = out.last_mut() {
                put32(b, ILV_MAP_USED, used as u32);
            }
            out.push([0u8; PAGE_SIZE]);
            used = 0;
        }
        let b = out
            .last_mut()
            .ok_or_else(|| invalid("get map: no open page"))?;
        let dst = ILV_MAP_DATA + used;
        b[dst..dst + len].copy_from_slice(&records[at..at + len]);
        used += len;
        at += len;
    }
    if let Some(b) = out.last_mut() {
        put32(b, ILV_MAP_USED, used as u32);
    }
    for (i, b) in out.iter_mut().enumerate() {
        let no = u32::try_from(i)
            .ok()
            .and_then(|i| first_page.checked_add(i))
            .ok_or_else(|| invalid("get map: a page past 2^32"))?;
        seal(b, identity.object_id, no, PAGE_TYPE_ILV_MAP, seed, k);
    }
    Ok(out)
}

/// IL2 (§I.2.4 M1-M4, §I.2.5): checks the map section `pages` (logical
/// pages `first_page..`) of a table of `key_pages` key pages, sealed under
/// `identity`, and returns each record's byte offset relative to the
/// section's start (`page index × 4,096 + 8 + position in the page`), one
/// per key page. `Corruption` on any failure, never a panic. M5 and M6
/// (against level 0) are the open's.
pub fn decode_ilv_map(
    pages: &[PageBuf],
    first_page: u32,
    identity: &ObjectIdentity,
    key_pages: u32,
) -> Result<Vec<u32>> {
    decode_ilv_map_with(
        pages,
        first_page,
        identity.seed(),
        identity.object_id,
        key_pages,
        gluon_simd::kernels(),
    )
}

/// [`decode_ilv_map`] with the table's seed and object id, by `k`. The
/// offsets are allocated with exactly `key_pages` slots (level 0's column,
/// charged by capacity).
fn decode_ilv_map_with(
    pages: &[PageBuf],
    first_page: u32,
    seed: u64,
    object_id: u64,
    key_pages: u32,
    k: &Kernels,
) -> Result<Vec<u32>> {
    ilv_map_offsets(pages, first_page, seed, object_id, key_pages, k).map_err(|f| corrupt(f.why))
}

/// IL9 (design 06 §I.5.1): a get-map fault, as `Db::verify` reports it:
/// the first failing rule (M1-M7), the map page (logical), the key page
/// ordinal whose record fails (M5-M7), whether the page's checksum failed
/// (M1), and why.
#[derive(Debug)]
struct MapFault {
    rule: crate::verify::Rule,
    page: u32,
    ordinal: Option<usize>,
    checksum: bool,
    why: String,
}

/// [`decode_ilv_map_with`], its failure as a [`MapFault`] (M1-M4).
fn ilv_map_offsets(
    pages: &[PageBuf],
    first_page: u32,
    seed: u64,
    object_id: u64,
    key_pages: u32,
    k: &Kernels,
) -> std::result::Result<Vec<u32>, MapFault> {
    use crate::verify::Rule;
    let fault = |rule: Rule, page: u32, why: String| MapFault {
        rule,
        page,
        ordinal: None,
        checksum: false,
        why,
    };
    // M4 before anything is sized by `key_pages`: each record is at least
    // one byte, so the section holds at most 4,064 per page.
    let kp = key_pages as usize;
    if kp > pages.len().saturating_mul(ILV_MAP_USED_MAX) {
        return Err(fault(
            Rule::M4,
            first_page,
            format!(
                "get map: {} pages cannot hold {key_pages} records",
                pages.len()
            ),
        ));
    }
    let mut offsets = Vec::with_capacity(kp);
    for (i, b) in pages.iter().enumerate() {
        let Some(no) = u32::try_from(i)
            .ok()
            .and_then(|i| first_page.checked_add(i))
        else {
            return Err(fault(
                Rule::M1,
                first_page,
                "get map: a page past 2^32".into(),
            ));
        };
        // M1.
        if let Err(e) = check_trailer(b, seed, object_id, no, PAGE_TYPE_ILV_MAP, "get-map page", k)
        {
            return Err(MapFault {
                checksum: !sealed_ok(b, seed, k),
                ..fault(Rule::M1, no, e.to_string())
            });
        }
        // M2.
        let used = le32(b, ILV_MAP_USED) as usize;
        if !(1..=ILV_MAP_USED_MAX).contains(&used) || le32(b, ILV_MAP_ZERO) != 0 {
            return Err(fault(
                Rule::M2,
                no,
                format!(
                    "get-map page at {no}: used {used} outside 1..=4,064, or the word at 4 is not 0"
                ),
            ));
        }
        let end = ILV_MAP_DATA + used;
        if !zero(k, &b[end..PAYLOAD_END]) {
            return Err(fault(
                Rule::M2,
                no,
                format!("get-map page at {no}: a non-zero byte after the records"),
            ));
        }
        // M3 and M4.
        let data = &b[ILV_MAP_DATA..end];
        // `i × 4,096 + 4,096` fits a u32: the section is below 2^32 pages
        // only if it is below 2^20 pages; checked once per page.
        let Some(page_base) = u32::try_from(i)
            .ok()
            .and_then(|i| i.checked_mul(PAGE_SIZE as u32))
            .filter(|b| b.checked_add(PAGE_SIZE as u32).is_some())
        else {
            return Err(fault(
                Rule::M4,
                first_page,
                "get map: an offset past 2^32".into(),
            ));
        };
        let mut at = 0;
        while at < used {
            let Some(len) = ilv_record_len(&data[at..]) else {
                return Err(fault(
                    Rule::M3,
                    no,
                    format!(
                        "get-map page at {no}: a record cut short at byte {}",
                        ILV_MAP_DATA + at
                    ),
                ));
            };
            if offsets.len() == kp {
                return Err(fault(
                    Rule::M4,
                    first_page,
                    format!("get map: more records than the {key_pages} key pages"),
                ));
            }
            // Below 4,096: `ILV_MAP_DATA + at < PAYLOAD_END`.
            offsets.push(page_base + (ILV_MAP_DATA + at) as u32);
            at += len;
        }
    }
    if offsets.len() != kp {
        return Err(fault(
            Rule::M4,
            first_page,
            format!(
                "get map: {} records for {key_pages} key pages",
                offsets.len()
            ),
        ));
    }
    Ok(offsets)
}

/// IL2 (§I.2.4 M5, M6): the records of a map section that passed M1-M4
/// (`map`, the section's pages; `offsets`, its records' offsets, one per
/// key page) against index level 0's `run` and page columns. One pass over
/// the records' bytes. `Corruption` on any failure, never a panic.
fn check_ilv_records(map: &[PageBuf], offsets: &[u32], l0: &Level0) -> Result<()> {
    if offsets.len() != l0.runs.len() || offsets.len() != l0.pages.len() {
        return Err(corrupt("get map: not one record per level 0 entry"));
    }
    for i in 0..offsets.len() {
        check_ilv_record(map, offsets, i, l0).map_err(|(_, why)| corrupt(why))?;
    }
    Ok(())
}

/// [`check_ilv_records`] for key page ordinal `i` (below `offsets.len()`
/// and level 0's length): the failing rule (M5 or M6) and why.
fn check_ilv_record(
    map: &[PageBuf],
    offsets: &[u32],
    i: usize,
    l0: &Level0,
) -> std::result::Result<(), (crate::verify::Rule, String)> {
    use crate::verify::Rule;
    let bad = |rule: Rule, why: &str| Err((rule, format!("get map: key page {i}'s record: {why}")));
    let (Some(&off), Some(&run), Some(&page)) = (offsets.get(i), l0.runs.get(i), l0.pages.get(i))
    else {
        return Err((Rule::M4, "get map: not one record per level 0 entry".into()));
    };
    let Some(rec) = map
        .get(off as usize / PAGE_SIZE)
        .and_then(|p| p.get(off as usize % PAGE_SIZE..PAYLOAD_END))
    else {
        return Err((Rule::M3, "get map: a record offset past the section".into()));
    };
    let n = rec.first().copied().unwrap_or(ILV_REC_NONE);
    match n {
        ILV_REC_UNLISTED => return Ok(()),
        ILV_REC_NONE => {
            if run != 0 {
                return bad(Rule::M5, "0x00 on a key page with own pages (M5)");
            }
            return Ok(());
        }
        _ => {}
    }
    let len = 2 + 2 * usize::from(n);
    let (Some(&d), Some(body)) = (rec.get(1), rec.get(2..len)) else {
        return Err((Rule::M3, "get map: a record past its page".into()));
    };
    // M5.
    if d > ILV_BACK_MAX {
        return bad(Rule::M5, "d above 16 (M5)");
    }
    let (pairs, _) = body.as_chunks::<2>();
    let mut seen = [0u64; 4];
    let mut far = 0u8;
    for (j, &[t, x]) in pairs.iter().enumerate() {
        let (w, bit) = (usize::from(t >> 6), 1u64 << (t & 63));
        if seen[w] & bit != 0 {
            return bad(Rule::M5, "a repeated tag (M5)");
        }
        seen[w] |= bit;
        let (carried, low) = (x & 0x80 != 0, x & 0x7F);
        far = far.max(low);
        if carried && d == 0 {
            return bad(Rule::M5, "x bit 7 with d 0 (M5)");
        }
        if j == 0 && d > 0 && !carried {
            return bad(Rule::M5, "d >= 1 and the first pair without x bit 7 (M5)");
        }
        if low == 0 && !carried {
            return bad(
                Rule::M5,
                "a pair ending on no own page without x bit 7 (M5)",
            );
        }
    }
    if far != run {
        return bad(Rule::M5, "the farthest own page is not level 0's run (M5)");
    }
    // M6: the `d − 1` entries before have no own page, and the one before
    // those has its last own page at `p − d`.
    if d > 0 {
        let d = usize::from(d);
        let Some(e) = i.checked_sub(d) else {
            return bad(Rule::M6, "d reaches before the first key page (M6)");
        };
        if l0
            .runs
            .get(e + 1..i)
            .is_none_or(|r| r.iter().any(|&r| r != 0))
        {
            return bad(
                Rule::M6,
                "a key page with own pages between it and its carried page (M6)",
            );
        }
        let (Some(&erun), Some(&epage)) = (l0.runs.get(e), l0.pages.get(e)) else {
            return bad(Rule::M6, "d reaches before the first key page (M6)");
        };
        let last = u64::from(epage) + u64::from(erun);
        if erun == 0 || last + d as u64 != u64::from(page) {
            return bad(
                Rule::M6,
                "the carried page is not the last own page d pages back (M6)",
            );
        }
    }
    Ok(())
}

/// IL2 (§I.2.4, §I.2.5): the map section of a region read `mp` (pages
/// `[filter_first, footer)`), M1-M6 against index level 0 `l0`, and its
/// offsets column. Only an ILV footer has one.
fn ilv_map_of_region(
    f: &Footer,
    mp: &[PageBuf],
    seed: u64,
    l0: &Level0,
    k: &Kernels,
) -> Result<Vec<u32>> {
    let first = ilv_map_first(f)?;
    let at = first
        .checked_sub(f.filter_first)
        .ok_or_else(|| corrupt("footer: the get map before filter_first"))? as usize;
    let map = mp
        .get(at..at + f.ilv_map_pages as usize)
        .ok_or_else(|| corrupt("get map: the section past the read"))?;
    let offsets = decode_ilv_map_with(map, first, seed, f.object_id, f.key_pages, k)?;
    check_ilv_records(map, &offsets, l0)?;
    Ok(offsets)
}

/// IL2 (§I.2.5 P3): the get map's first page, `index_first −
/// ilv_map_pages`, which `parse_footer` tiled.
fn ilv_map_first(f: &Footer) -> Result<u32> {
    f.index_first
        .checked_sub(f.ilv_map_pages)
        .ok_or_else(|| corrupt("footer: the get map before page 0"))
}

/// Slice 049a (design 05 §2.4): a table's extended bounds `(smallest,
/// largest, bound_flags)` from its footer and its fragments. `smallest` is
/// the lower of the first point key and the first fragment's start. With
/// `p` the last point key and `e` the last fragment's end: an unbounded
/// last fragment gives `("", 2)`; `e > p`, or no entries, `(e, 1)`
/// (exclusive); otherwise `(p, 0)` (`e = p` among them: the fragment does
/// not hold `p`). Without fragments (`None` or empty): the point bounds,
/// inclusive.
pub fn extended_bounds(footer: &Footer, frags: Option<&FragList>) -> (Vec<u8>, Vec<u8>, u8) {
    let points = (footer.entries > 0).then_some((&footer.smallest[..], &footer.largest[..]));
    let Some((l, last)) = frags.and_then(|l| Some((l, l.len().checked_sub(1)?))) else {
        return (footer.smallest.clone(), footer.largest.clone(), 0);
    };
    let first = l.start(0);
    let smallest = match points {
        Some((s, _)) if s < first => s,
        _ => first,
    }
    .to_vec();
    match (l.end(last), points) {
        (None, _) => (smallest, Vec::new(), 2),
        (Some(e), None) => (smallest, e.to_vec(), 1),
        (Some(e), Some((_, p))) if e > p => (smallest, e.to_vec(), 1),
        (Some(_), Some((_, p))) => (smallest, p.to_vec(), 0),
    }
}

/// Slice 049a: the range-tombstone section of `frags` (canonical, not
/// empty) as its stream records, written straight into `n_pages` pages
/// (design 05 §2.2): each page `used`, a zero word, then `used` stream
/// bytes, every page but the last full. Not sealed.
fn section_pages(frags: &FragList, n_pages: usize) -> Vec<PageBuf> {
    struct Out {
        pages: Vec<PageBuf>,
        /// Stream bytes in the last page.
        used: usize,
    }
    impl Out {
        fn put(&mut self, mut b: &[u8]) {
            while !b.is_empty() {
                if self.pages.is_empty() || self.used == RD_USED_MAX {
                    self.pages.push([0u8; PAGE_SIZE]);
                    self.used = 0;
                }
                let take = b.len().min(RD_USED_MAX - self.used);
                if let Some(page) = self.pages.last_mut() {
                    let at = RD_STREAM + self.used;
                    page[at..at + take].copy_from_slice(&b[..take]);
                    self.used += take;
                    put32(page, RD_USED, self.used as u32);
                }
                b = &b[take..];
            }
        }
    }
    let mut out = Out {
        pages: Vec::with_capacity(n_pages),
        used: 0,
    };
    let mut head = Vec::with_capacity(30);
    for i in 0..frags.len() {
        let (start, end, seqs) = (frags.start(i), frags.end(i), frags.seqs(i));
        head.clear();
        crate::coding::put_varint(&mut head, start.len() as u64);
        crate::coding::put_varint(&mut head, end.map_or(0, <[u8]>::len) as u64);
        crate::coding::put_varint(&mut head, seqs.len() as u64);
        out.put(&head);
        out.put(start);
        out.put(end.unwrap_or_default());
        for q in seqs {
            out.put(&q.to_le_bytes());
        }
    }
    out.pages
}

/// Slice 049a: the stream of a verified section, read across its pages (a
/// record may cross a page boundary) without copying it whole: a key that
/// crosses is copied into a scratch buffer of [`MAX_KEY_LEN`] bytes.
struct Stream<'a> {
    pages: &'a [PageBuf],
    /// The page being read, and the offset in its stream bytes.
    page: usize,
    at: usize,
}

impl<'a> Stream<'a> {
    /// The stream bytes of page `i` (its `used` was verified).
    fn part(&self, i: usize) -> &'a [u8] {
        self.pages.get(i).map_or(&[][..], |b| {
            let used = (le32(b, RD_USED) as usize).min(RD_USED_MAX);
            &b[RD_STREAM..RD_STREAM + used]
        })
    }

    /// The bytes not yet read in the current page, moving to the next page
    /// when it is done; empty at the stream's end.
    fn rest(&mut self) -> &'a [u8] {
        loop {
            if self.page >= self.pages.len() {
                return &[];
            }
            let p = self.part(self.page);
            if self.at < p.len() {
                return &p[self.at..];
            }
            self.page += 1;
            self.at = 0;
        }
    }

    fn at_end(&mut self) -> bool {
        self.rest().is_empty()
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self
            .rest()
            .first()
            .ok_or_else(|| corrupt("range tombstones: the stream ends inside a record"))?;
        self.at += 1;
        Ok(b)
    }

    /// A canonical LEB128 varint of at most `max`.
    fn varint(&mut self, max: u64) -> Result<u64> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.u8()?;
            if i == 9 && b > 1 {
                return Err(corrupt("range tombstones: a varint overflows"));
            }
            v |= u64::from(b & 0x7F) << (7 * i);
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err(corrupt("range tombstones: a non-canonical varint"));
                }
                if v > max {
                    return Err(corrupt(format!(
                        "range tombstones: a length of {v}, above {max}"
                    )));
                }
                return Ok(v);
            }
        }
        Err(corrupt("range tombstones: a varint is too long"))
    }

    /// The next `n` bytes (`n <= scratch.len()`): in place when they lie in
    /// one page, else copied into `scratch`.
    fn bytes<'s>(&mut self, n: usize, scratch: &'s mut [u8]) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        let r = self.rest();
        if r.len() >= n {
            self.at += n;
            return Ok(&r[..n]);
        }
        let out = scratch
            .get_mut(..n)
            .ok_or_else(|| corrupt("range tombstones: a key above 1,024 bytes"))?;
        let mut got = 0;
        while got < n {
            let r = self.rest();
            if r.is_empty() {
                return Err(corrupt("range tombstones: the stream ends inside a record"));
            }
            let take = r.len().min(n - got);
            out[got..got + take].copy_from_slice(&r[..take]);
            got += take;
            self.at += take;
        }
        Ok(out)
    }

    fn u64(&mut self) -> Result<Seq> {
        let mut d = [0u8; 8];
        let b = self.bytes(8, &mut d)?;
        let mut w = [0u8; 8];
        w.copy_from_slice(b);
        Ok(u64::from_le_bytes(w))
    }
}

/// Slice 049a: verifies the range-tombstone section `pages` (logical pages
/// `first..`) of the table with footer `f`, whose `rd` is `rd` (rules 1 to
/// 3 held), and decodes it into a flat list (design 05 §2.3, rules 4 to
/// 10): each page's trailer (type 9, the object's id, its own number),
/// `used` (4,064 in every page but the last, `1..=4,064` in it), the zero
/// reserved word and the zeros after `used`; then exactly `rd_fragments`
/// records ending exactly at the stream's end, with canonical varints,
/// keys of at most 1,024 bytes, `start < end` when bounded and only the
/// last unbounded, sorted without overlap, non-empty strictly descending
/// lists within `[rd_min_seq, rd_max_seq]` attaining both, the totals
/// equal to `rd_seqs` and `rd_key_bytes`, and the canonical form. The
/// list's columns are sized by the footer's totals (which rule 3 bounded
/// by the section's size) and filled with no further allocation, but for
/// the fence above 16 fragments and the copy of a long list that crosses
/// a page.
fn decode_section(
    f: &Footer,
    rd: &FooterRd,
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    k: &Kernels,
) -> Result<FragList> {
    if pages.len() != rd.pages as usize {
        return Err(corrupt("range tombstones: a short read of the section"));
    }
    for (i, b) in pages.iter().enumerate() {
        let no = first
            .checked_add(i as u32)
            .ok_or_else(|| corrupt("range tombstones: a page past 2^32"))?;
        check_trailer(
            b,
            seed,
            f.object_id,
            no,
            PAGE_TYPE_RANGE_DEL,
            "range tombstone page",
            k,
        )?;
        let used = le32(b, RD_USED) as usize;
        let last = i + 1 == pages.len();
        let ok_used = if last {
            (1..=RD_USED_MAX).contains(&used)
        } else {
            used == RD_USED_MAX
        };
        if !ok_used || le32(b, RD_RESERVED) != 0 || !zero(k, &b[RD_STREAM + used..PAYLOAD_END]) {
            return Err(corrupt(format!(
                "range tombstone page at {no}: used, the reserved word or a byte after the \
                 stream is wrong"
            )));
        }
    }
    // Rule 3 bounded the totals by the section's bytes (at most 2^44).
    let (n, total_seqs) = (rd.fragments as usize, rd.seqs as usize);
    let key_bytes = usize::try_from(rd.key_bytes)
        .map_err(|_| corrupt("range tombstones: rd_key_bytes above the address space"))?;
    let mut b = FragListBuilder::with_capacity(n, total_seqs, key_bytes);
    let mut s = Stream {
        pages,
        page: 0,
        at: 0,
    };
    let (mut start_buf, mut end_buf) = ([0u8; MAX_KEY_LEN], [0u8; MAX_KEY_LEN]);
    // A list's sequences, reused; at most the stream's bytes over 8.
    let mut seqs: Vec<Seq> = Vec::new();
    let (mut seen_seqs, mut seen_keys) = (0u64, 0u64);
    let (mut lo, mut hi) = (Seq::MAX, 0);
    let max_key = MAX_KEY_LEN as u64;
    for i in 0..n {
        let start_len = s.varint(max_key)? as usize;
        let end_len = s.varint(max_key)? as usize;
        let n_seqs = s.varint(u64::from(rd.seqs))?;
        if n_seqs == 0 {
            return Err(corrupt(format!(
                "range tombstones: fragment {i} has no sequence"
            )));
        }
        if end_len == 0 && i + 1 != n {
            return Err(corrupt(format!(
                "range tombstones: fragment {i} is unbounded and not the last"
            )));
        }
        seen_seqs += n_seqs;
        seen_keys += (start_len + end_len) as u64;
        if seen_seqs > u64::from(rd.seqs) || seen_keys > rd.key_bytes {
            return Err(corrupt(
                "range tombstones: the stream holds more sequences or key bytes than the footer",
            ));
        }
        let start = s.bytes(start_len, &mut start_buf)?;
        let end = match end_len {
            0 => None,
            len => Some(s.bytes(len, &mut end_buf)?),
        };
        seqs.clear();
        // `n_seqs <= rd_seqs`, which rule 3 bounded by the section.
        seqs.reserve(n_seqs as usize);
        for _ in 0..n_seqs {
            let q = s.u64()?;
            if q < rd.min_seq || q > rd.max_seq {
                return Err(corrupt(format!(
                    "range tombstones: fragment {i}: sequence {q} outside [rd_min_seq, \
                     rd_max_seq]"
                )));
            }
            lo = lo.min(q);
            hi = hi.max(q);
            seqs.push(q);
        }
        b.push(start, end, &seqs)
            .map_err(|e| corrupt(format!("range tombstones: fragment {i}: {e}")))?;
    }
    if !s.at_end() {
        return Err(corrupt(
            "range tombstones: the stream does not end after rd_fragments records",
        ));
    }
    if seen_seqs != u64::from(rd.seqs) || seen_keys != rd.key_bytes {
        return Err(corrupt(
            "range tombstones: rd_seqs or rd_key_bytes differs from the stream's",
        ));
    }
    if lo != rd.min_seq || hi != rd.max_seq {
        return Err(corrupt(
            "range tombstones: rd_min_seq or rd_max_seq is not attained",
        ));
    }
    let list = b.finish();
    if !list.is_canonical() && !planted(Canary::RdAcceptsEqualTouching) {
        return Err(corrupt(
            "range tombstones: touching fragments with equal lists (not canonical)",
        ));
    }
    Ok(list)
}

const F_VERSION: usize = 0x08;
const F_FLAGS: usize = 0x0C;
const F_OBJECT_ID: usize = 0x10;
const F_NONCE: usize = 0x18;
const F_UUID: usize = 0x20;
const F_SHARD: usize = 0x30;
const F_KEY_PAGES: usize = 0x34;
const F_GROUP_PAGES: usize = 0x38;
const F_LARGE_FIRST: usize = 0x3C;
const F_LARGE_PAGES: usize = 0x40;
const F_WINDOW_FIRST: usize = 0x44;
const F_WINDOW_PAGES: usize = 0x48;
const F_WINDOW_KEYS: usize = 0x4C;
const F_FILTER_FIRST: usize = 0x50;
const F_FILTER_PPP: usize = 0x54;
const F_FILTER_BLOCKS: usize = 0x58;
const F_FILTER_MILLIBITS: usize = 0x5C;
const F_FILTER_PLANES: usize = 0x60;
const F_FILTER_HASH: usize = 0x61;
const F_INDEX_LEVELS: usize = 0x62;
const F_RESERVED_63: usize = 0x63;
const F_INDEX_FIRST: usize = 0x64;
const F_INDEX_PAGES: usize = 0x68;
const F_INDEX_ROOT: usize = 0x6C;
const F_ENTRIES: usize = 0x70;
const F_DISTINCT: usize = 0x78;
const F_TOMBSTONES: usize = 0x80;
const F_MIN_SEQ: usize = 0x88;
const F_MAX_SEQ: usize = 0x90;
const F_RAW_KEY: usize = 0x98;
const F_RAW_VALUE: usize = 0xA0;
const F_SMALLEST_LEN: usize = 0xA8;
const F_LARGEST_LEN: usize = 0xAA;
const F_TCP_LEN: usize = 0xAC;
const F_RESERVED_AE: usize = 0xAE;
const F_RUN_BYTES: usize = 0xB0;
const F_LARGE_BYTES: usize = 0xB8;
const F_INLINE_MAX: usize = 0xC0;
const F_OLD_INLINE_MAX: usize = 0xC2;
const F_RESERVED_C4: usize = 0xC4;
/// Slice 049a: the range-tombstone fields (flag bit 0 set), then reserved
/// `0xE8..0x100`.
const F_RD_PAGES: usize = 0xC4;
const F_RD_FRAGMENTS: usize = 0xC8;
const F_RD_SEQS: usize = 0xCC;
const F_RD_MIN_SEQ: usize = 0xD0;
const F_RD_MAX_SEQ: usize = 0xD8;
const F_RD_KEY_BYTES: usize = 0xE0;
const F_RESERVED_E8: usize = 0xE8;
/// Slice CB (design 06 §3.3 with §I.8's amendment): the codec fields,
/// `0xE8..0xF2`, then `0xF2..0xF4` zero; `packed_raw_bytes` at `0xF8`; the
/// dictionary directory from `0x900` (16 bytes an entry, zero after it).
const F_DICT_FIRST: usize = 0xE8;
const F_DICT_PAGES: usize = 0xEC;
const F_DICT_COUNT: usize = 0xF0;
const F_CODEC_MASK: usize = 0xF1;
const F_RESERVED_F2: usize = 0xF2;
/// IL2 (design 06 §I.2.5): `ilv_map_pages`.
const F_ILV_MAP_PAGES: usize = 0xF4;
const F_PACKED_RAW: usize = 0xF8;
const F_DICT_DIR: usize = 0x900;
/// Bytes of one directory entry: `u64 dict_id`, `u32 first`, `u32 len`.
const DICT_ENTRY_LEN: usize = 16;
/// Slice CB (F11): the most pages of the dictionary region (8 × 16).
const MAX_DICT_PAGES: u32 = 128;
/// Slice 049a: footer flag bit 0, `HAS_RANGE_DELS`.
const FLAG_HAS_RANGE_DELS: u32 = 1;
/// IL2 (design 06 §I.2.5): footer flag bit 1, `ILV_TABLE`.
const FLAG_ILV_TABLE: u32 = 2;
/// Slice 049a: stream bytes per range-tombstone section page.
const RD_USED_MAX: usize = PAYLOAD_END - RD_STREAM;
/// Slice 049a: a section page's `used`, its reserved word, its stream.
const RD_USED: usize = 0x00;
const RD_RESERVED: usize = 0x04;
const RD_STREAM: usize = 0x08;
/// The smallest stream record: three one-byte varints and one sequence.
const RD_MIN_RECORD: u64 = 11;
const F_SMALLEST: usize = 0x100;
const F_LARGEST: usize = 0x500;
const F_KEYS_END: usize = 0x900;
/// `filter_hash`: XXH3-64 with `SEED_TABLE` (`key_hash`).
const FILTER_HASH_XXH3: u8 = 1;

/// Encodes `f` as the footer page at `page_no`, sealed under the object's
/// seed. The caller checked the key lengths (at most 1,024 bytes).
fn encode_footer(f: &Footer, page_no: u32, seed: u64, k: &Kernels) -> PageBuf {
    let mut b = [0u8; PAGE_SIZE];
    b[..8].copy_from_slice(&FOOTER_MAGIC);
    put32(&mut b, F_VERSION, TABLE_VERSION);
    put32(
        &mut b,
        F_FLAGS,
        (u32::from(f.rd.is_some()) * FLAG_HAS_RANGE_DELS)
            | (u32::from(f.ilv_map_pages > 0) * FLAG_ILV_TABLE),
    );
    put64(&mut b, F_OBJECT_ID, f.object_id);
    put64(&mut b, F_NONCE, f.nonce);
    b[F_UUID..F_UUID + 16].copy_from_slice(&f.store_uuid);
    put32(&mut b, F_SHARD, f.origin_shard);
    put32(&mut b, F_KEY_PAGES, f.key_pages);
    put32(&mut b, F_GROUP_PAGES, f.group_pages);
    put32(&mut b, F_LARGE_FIRST, f.large_first);
    put32(&mut b, F_LARGE_PAGES, f.large_pages);
    put32(&mut b, F_FILTER_FIRST, f.filter_first);
    put32(&mut b, F_FILTER_PPP, f.filter_pages_per_plane);
    put32(&mut b, F_FILTER_BLOCKS, f.filter_blocks);
    put32(&mut b, F_FILTER_MILLIBITS, f.filter_millibits_per_key);
    b[F_FILTER_PLANES] = f.filter_planes;
    // Slice 049a (decision 2): an entry-free table has no filter.
    b[F_FILTER_HASH] = if f.entries == 0 { 0 } else { FILTER_HASH_XXH3 };
    b[F_INDEX_LEVELS] = f.index_levels;
    put32(&mut b, F_INDEX_FIRST, f.index_first);
    put32(&mut b, F_INDEX_PAGES, f.index_pages);
    put32(&mut b, F_INDEX_ROOT, f.index_root);
    put64(&mut b, F_ENTRIES, f.entries);
    put64(&mut b, F_DISTINCT, f.distinct_keys);
    put64(&mut b, F_TOMBSTONES, f.tombstones);
    put64(&mut b, F_MIN_SEQ, f.min_seq);
    put64(&mut b, F_MAX_SEQ, f.max_seq);
    put64(&mut b, F_RAW_KEY, f.raw_key_bytes);
    put64(&mut b, F_RAW_VALUE, f.raw_value_bytes);
    put16(&mut b, F_SMALLEST_LEN, f.smallest.len() as u16);
    put16(&mut b, F_LARGEST_LEN, f.largest.len() as u16);
    put16(&mut b, F_TCP_LEN, f.tcp_len);
    put64(&mut b, F_RUN_BYTES, f.run_value_bytes);
    put64(&mut b, F_LARGE_BYTES, f.large_value_bytes);
    put16(&mut b, F_INLINE_MAX, f.inline_max);
    put16(&mut b, F_OLD_INLINE_MAX, f.old_inline_max);
    if let Some(rd) = &f.rd {
        put32(&mut b, F_RD_PAGES, rd.pages);
        put32(&mut b, F_RD_FRAGMENTS, rd.fragments);
        put32(&mut b, F_RD_SEQS, rd.seqs);
        put64(&mut b, F_RD_MIN_SEQ, rd.min_seq);
        put64(&mut b, F_RD_MAX_SEQ, rd.max_seq);
        put64(&mut b, F_RD_KEY_BYTES, rd.key_bytes);
    }
    // IL2: 0 on a runs table, so its footer is byte-identical (P2).
    put32(&mut b, F_ILV_MAP_PAGES, f.ilv_map_pages);
    // Slice CB (§3.3): every codec field is 0 on a codec-0 table, whose
    // footer is then byte-identical (F10). The directory has at most 8
    // entries (the builder writes one).
    let c = &f.codec;
    put32(&mut b, F_DICT_FIRST, c.dict_first);
    put32(&mut b, F_DICT_PAGES, c.dict_pages);
    b[F_DICT_COUNT] = c.dicts.len().min(MAX_DICTS) as u8;
    b[F_CODEC_MASK] = c.codec_mask;
    put64(&mut b, F_PACKED_RAW, c.packed_raw_bytes);
    for (i, d) in c.dicts.iter().take(MAX_DICTS).enumerate() {
        let at = F_DICT_DIR + DICT_ENTRY_LEN * i;
        put64(&mut b, at, d.dict_id);
        put32(&mut b, at + 8, d.first);
        put32(&mut b, at + 12, d.len);
    }
    b[F_SMALLEST..F_SMALLEST + f.smallest.len()].copy_from_slice(&f.smallest);
    b[F_LARGEST..F_LARGEST + f.largest.len()].copy_from_slice(&f.largest);
    seal(&mut b, f.object_id, page_no, PAGE_TYPE_FOOTER, seed, k);
    b
}

/// Parses and verifies the footer page of an object of `pages` pages whose
/// manifest entry names `identity`: the checksum under `identity.seed()`,
/// the trailer (`page_type` 6, `page_no = pages − 1`), magic, version,
/// flags and every reserved byte zero, the identity fields equal to
/// `identity`, the tiling of every section up to `pages` (window fields
/// zero), and every rule of design 04 §1.8 "Footer" and design 03 §1.6
/// "Footer" (filter planes in {1, 2, 4} with `filter_pages_per_plane =
/// ceil(filter_blocks / (126 × planes))` and `filter_blocks ≥ 1`;
/// `index_root = index_first + index_pages − 1`; `index_levels ≥ 1`; key
/// lengths, `tcp_len`, seqs). `Corruption` on any failure, never a panic.
pub fn parse_footer(page: &PageBuf, pages: u32, identity: &ObjectIdentity) -> Result<Footer> {
    parse_footer_with(page, pages, identity, gluon_simd::kernels())
}

fn parse_footer_with(
    page: &PageBuf,
    pages: u32,
    identity: &ObjectIdentity,
    k: &Kernels,
) -> Result<Footer> {
    parse_footer_ruled(page, pages, identity, k).map_err(|f| f.error)
}

/// Slice CC (IL9+IL10 minor 4): a footer [`parse_footer_ruled`] refused:
/// the error, and the rule of design 06 its check enforces (P1-P5 of
/// §I.2.5, F1 and F10-F17 of §3.3; every bound with no rule of its own is
/// P4, "every existing bound is unchanged and still holds"). `Db::verify`
/// takes the rule from here, never from the error's text.
#[derive(Debug)]
pub(crate) struct FooterFault {
    pub error: Error,
    pub rule: crate::verify::Rule,
}

/// Slice FMT-A: `e` naming the table file it was read from: a page parse
/// does not know its file. Only ever called on an error.
#[cold]
fn in_table(e: Error, file: &dyn ReadableFile, object_id: u64) -> Error {
    e.in_file(|| {
        let name = || PathBuf::from(format!("{object_id:016x}.gtb"));
        file.path().unwrap_or_else(name)
    })
}

/// Slice FMT-A: what a newer build wrote in the footer `b` of a table of
/// `pages` pages, whose trailer and magic verify: another version, or a
/// flag, codec or `codec_mask` bit no format version has used.
#[cold]
fn unknown_footer(b: &PageBuf, pages: u32, id: &ObjectIdentity, k: &Kernels) -> Option<Unknown> {
    let sealed = k.xxh3_4088(b.first_chunk::<T_CHECKSUM>()?, id.seed()) == le64(b, T_CHECKSUM)
        && le64(b, T_OBJECT_ID) == id.object_id
        && Some(le32(b, T_PAGE_NO)) == pages.checked_sub(1)
        && b[T_PAGE_TYPE] == PAGE_TYPE_FOOTER
        && b[..8] == FOOTER_MAGIC;
    if !sealed {
        return None;
    }
    let flags = le32(b, F_FLAGS);
    let known = FLAG_HAS_RANGE_DELS | FLAG_ILV_TABLE;
    let (what, found, supported) = if le32(b, F_VERSION) != TABLE_VERSION {
        ("table version", le32(b, F_VERSION), TABLE_VERSION)
    } else if flags & !known != 0 {
        ("table flags", flags, known)
    } else if b[T_CODEC] > 1 {
        ("footer codec", b[T_CODEC].into(), 1)
    } else if b[F_CODEC_MASK] & !crate::page::CODEC_MASK_SIMDLZ != 0 {
        let known = crate::page::CODEC_MASK_SIMDLZ;
        ("table codec mask", b[F_CODEC_MASK].into(), known.into())
    } else {
        return None;
    };
    Some(Unknown {
        what,
        found: found.into(),
        supported: supported.into(),
    })
}

/// [`parse_footer_with`], each failure tagged with its rule
/// ([`FooterFault`]). Slice FMT-A: every footer a newer build wrote fails a
/// rule below; which one says nothing, so it is judged whole here.
pub(crate) fn parse_footer_ruled(
    page: &PageBuf,
    pages: u32,
    identity: &ObjectIdentity,
    k: &Kernels,
) -> std::result::Result<Footer, FooterFault> {
    parse_footer_known(page, pages, identity, k).map_err(|f| {
        match unknown_footer(page, pages, identity, k) {
            Some(u) => FooterFault {
                error: u.error(),
                rule: f.rule,
            },
            None => f,
        }
    })
}

fn parse_footer_known(
    page: &PageBuf,
    pages: u32,
    identity: &ObjectIdentity,
    k: &Kernels,
) -> std::result::Result<Footer, FooterFault> {
    use crate::verify::Rule;
    let b = page;
    let fault = |rule: Rule, error: Error| FooterFault { error, rule };
    let Some(footer_no) = pages.checked_sub(1) else {
        return Err(fault(Rule::P4, corrupt("an object of 0 pages")));
    };
    // The trailer: its codec byte is F1's (a footer page's is 0); every
    // other trailer check is a bound (P4).
    if let Err(e) = check_trailer(
        b,
        identity.seed(),
        identity.object_id,
        footer_no,
        PAGE_TYPE_FOOTER,
        "footer",
        k,
    ) {
        // Every trailer check before the codec byte's passed: the codec
        // byte (or `dict`) is what failed.
        let before_codec = b
            .first_chunk::<T_CHECKSUM>()
            .map(|c| k.xxh3_4088(c, identity.seed()))
            == Some(le64(b, T_CHECKSUM))
            && le64(b, T_OBJECT_ID) == identity.object_id
            && le32(b, T_PAGE_NO) == footer_no
            && b[T_PAGE_TYPE] == PAGE_TYPE_FOOTER;
        let rule = if b[T_CODEC] != 0 && before_codec {
            Rule::F1
        } else {
            Rule::P4
        };
        return Err(fault(rule, e));
    }
    let bad = |rule: Rule, msg: &str| Err(fault(rule, corrupt(format!("footer: {msg}"))));
    if b[..8] != FOOTER_MAGIC {
        return bad(Rule::P4, "bad magic");
    }
    if le32(b, F_VERSION) != TABLE_VERSION {
        return bad(Rule::P4, "version is not 2");
    }
    // Slice 049a: flag bit 0 (`HAS_RANGE_DELS`); IL2 (P1): bit 1
    // (`ILV_TABLE`).
    let flags = le32(b, F_FLAGS);
    if flags & !(FLAG_HAS_RANGE_DELS | FLAG_ILV_TABLE) != 0 {
        return bad(Rule::P1, "a flag bit above bit 1 is set");
    }
    let has_rd = flags & FLAG_HAS_RANGE_DELS != 0;
    // IL2 (P2): `ilv_map_pages` is non-zero exactly with `ILV_TABLE`, so a
    // parsed footer's bit is `ilv_map_pages > 0`.
    let ilv_map_pages = le32(b, F_ILV_MAP_PAGES);
    if (flags & FLAG_ILV_TABLE != 0) != (ilv_map_pages > 0) {
        return bad(
            Rule::P2,
            "ILV_TABLE without ilv_map_pages, or ilv_map_pages without ILV_TABLE",
        );
    }
    let mut store_uuid = [0u8; 16];
    store_uuid.copy_from_slice(&b[F_UUID..F_UUID + 16]);
    let object_id = le64(b, F_OBJECT_ID);
    let nonce = le64(b, F_NONCE);
    let origin_shard = le32(b, F_SHARD);
    if object_id != identity.object_id
        || nonce != identity.nonce
        || store_uuid != identity.store_uuid
        || origin_shard != identity.origin_shard
    {
        return bad(Rule::P4, "the identity is not the manifest's");
    }

    // Reserved bytes and the key lengths, before anything is sized.
    let smallest_len = usize::from(le16(b, F_SMALLEST_LEN));
    let largest_len = usize::from(le16(b, F_LARGEST_LEN));
    if smallest_len > MAX_KEY_LEN || largest_len > MAX_KEY_LEN {
        return bad(Rule::P4, "a key above 1,024 bytes");
    }
    if le32(b, F_WINDOW_FIRST) != 0 || le32(b, F_WINDOW_PAGES) != 0 || le32(b, F_WINDOW_KEYS) != 0 {
        return bad(
            Rule::P4,
            "window fields are not 0 (window pages are reserved)",
        );
    }
    // With the flag clear, `0xC4..0xE8` is zero; with it set, the `rd_*`
    // fields fill it (slice 049a, rule 1). Slice CB: the codec fields at
    // `0xE8..0xF2`, `0xF2..0xF4` zero, `packed_raw_bytes` at `0xF8` and
    // the directory from `0x900`, zero after its `dict_count` entries (F11
    // bounds the count first). IL2 (P5): `ilv_map_pages` at `0xF4`.
    let dict_count = usize::from(b[F_DICT_COUNT]);
    if dict_count > MAX_DICTS {
        return bad(Rule::F11, "dict_count above 8");
    }
    let dir_end = F_DICT_DIR + DICT_ENTRY_LEN * dict_count;
    let reserved_from = if has_rd { F_RESERVED_E8 } else { F_RESERVED_C4 };
    if b[F_RESERVED_63] != 0
        || le16(b, F_RESERVED_AE) != 0
        || !zero(k, &b[reserved_from..F_DICT_FIRST])
        || !zero(k, &b[F_RESERVED_F2..F_ILV_MAP_PAGES])
        || !zero(k, &b[F_SMALLEST + smallest_len..F_LARGEST])
        || !zero(k, &b[F_LARGEST + largest_len..F_KEYS_END])
    {
        return bad(Rule::P5, "a reserved byte is not 0");
    }
    // F13: the bytes after the directory's last entry are zero.
    if !zero(k, &b[dir_end..PAYLOAD_END]) {
        return bad(
            Rule::F13,
            "a non-zero byte after the dictionary directory (F13)",
        );
    }
    let codec = match parse_footer_codec(b, dict_count) {
        Ok(c) => c,
        Err((rule, m)) => return bad(rule, m),
    };

    let f = Footer {
        object_id,
        nonce,
        store_uuid,
        origin_shard,
        key_pages: le32(b, F_KEY_PAGES),
        group_pages: le32(b, F_GROUP_PAGES),
        large_first: le32(b, F_LARGE_FIRST),
        large_pages: le32(b, F_LARGE_PAGES),
        filter_first: le32(b, F_FILTER_FIRST),
        filter_pages_per_plane: le32(b, F_FILTER_PPP),
        filter_blocks: le32(b, F_FILTER_BLOCKS),
        filter_millibits_per_key: le32(b, F_FILTER_MILLIBITS),
        filter_planes: b[F_FILTER_PLANES],
        index_levels: b[F_INDEX_LEVELS],
        index_first: le32(b, F_INDEX_FIRST),
        index_pages: le32(b, F_INDEX_PAGES),
        index_root: le32(b, F_INDEX_ROOT),
        entries: le64(b, F_ENTRIES),
        distinct_keys: le64(b, F_DISTINCT),
        tombstones: le64(b, F_TOMBSTONES),
        min_seq: le64(b, F_MIN_SEQ),
        max_seq: le64(b, F_MAX_SEQ),
        raw_key_bytes: le64(b, F_RAW_KEY),
        raw_value_bytes: le64(b, F_RAW_VALUE),
        tcp_len: le16(b, F_TCP_LEN),
        run_value_bytes: le64(b, F_RUN_BYTES),
        large_value_bytes: le64(b, F_LARGE_BYTES),
        inline_max: le16(b, F_INLINE_MAX),
        old_inline_max: le16(b, F_OLD_INLINE_MAX),
        smallest: b[F_SMALLEST..F_SMALLEST + smallest_len].to_vec(),
        largest: b[F_LARGEST..F_LARGEST + largest_len].to_vec(),
        rd: has_rd.then(|| FooterRd {
            pages: le32(b, F_RD_PAGES),
            fragments: le32(b, F_RD_FRAGMENTS),
            seqs: le32(b, F_RD_SEQS),
            min_seq: le64(b, F_RD_MIN_SEQ),
            max_seq: le64(b, F_RD_MAX_SEQ),
            key_bytes: le64(b, F_RD_KEY_BYTES),
        }),
        ilv_map_pages,
        codec,
    };
    let u = u64::from;

    // Slice 049a: the section's fields (rules 1, 3 and 8's bounds), before
    // anything is sized by them.
    let rd_pages = match &f.rd {
        Some(rd) => {
            if let Err(m) = check_footer_rd(rd) {
                return bad(Rule::P4, m);
            }
            rd.pages
        }
        None => 0,
    };
    if f.entries == 0 {
        return check_entry_free(f, b[F_FILTER_HASH], pages).or_else(|(rule, m)| bad(rule, m));
    }

    // Groups (design 04 §1.8 "Footer").
    if f.key_pages == 0 || f.group_pages < f.key_pages || u(f.group_pages) > 65 * u(f.key_pages) {
        return bad(
            Rule::P4,
            "not 1 <= key_pages <= group_pages <= 65 x key_pages",
        );
    }
    // IL2 (P2): one record per key page, at least one byte each.
    if f.ilv_map_pages > f.key_pages {
        return bad(Rule::P2, "ilv_map_pages above key_pages");
    }
    if f.large_first != f.group_pages {
        return bad(Rule::P4, "large_first is not group_pages");
    }
    // Filter.
    if b[F_FILTER_HASH] != FILTER_HASH_XXH3 {
        return bad(Rule::P4, "filter_hash is not 1");
    }
    if !matches!(f.filter_planes, 1 | 2 | 4) {
        return bad(Rule::P4, "filter_planes is not 1, 2 or 4");
    }
    let per_page = u(FILTER_SLOTS_PER_PLANE) * u64::from(f.filter_planes);
    if f.filter_blocks == 0 || u(f.filter_pages_per_plane) != u(f.filter_blocks).div_ceil(per_page)
    {
        return bad(
            Rule::P4,
            "filter_blocks is 0 or filter_pages_per_plane is not ceil(blocks / slots)",
        );
    }
    // Tiling: groups, large, (no windows), filter, the range-tombstone
    // section (slice 049a, decision 1), the get map (IL2, P3: an
    // equality), index, footer.
    // Slice CB (F12, §I.8): the dictionary region between the large region
    // and the filter, at `group_pages + large_pages` when it has pages.
    let dict_first = u(f.group_pages) + u(f.large_pages);
    let c = &f.codec;
    if u(c.dict_first) != if c.dict_pages > 0 { dict_first } else { 0 } {
        return bad(
            Rule::F12,
            "dict_first is not group_pages + large_pages (F12)",
        );
    }
    let filter_first = dict_first + u(c.dict_pages);
    let rd_first = filter_first + u64::from(f.filter_planes) * u(f.filter_pages_per_plane);
    let index_first = rd_first + u(rd_pages) + u(f.ilv_map_pages);
    if u(f.filter_first) != filter_first || u(f.index_first) != index_first {
        return bad(Rule::P3, "filter_first or index_first does not tile");
    }
    // Slice CB (F16): `0 < packed_raw_bytes ≤ entries × 65,536` with a
    // codec (F10 made it 0 without one). Nothing is sized from it.
    if c.codec_mask != 0
        && (c.packed_raw_bytes == 0
            || u128::from(c.packed_raw_bytes)
                > u128::from(f.entries) * crate::compress::MAX_RAW_LEN as u128)
    {
        return bad(
            Rule::F16,
            "packed_raw_bytes is 0 or above entries x 65,536 (F16)",
        );
    }
    if f.index_levels == 0 || f.index_pages < u32::from(f.index_levels) {
        return bad(Rule::P4, "index_levels is 0 or above index_pages");
    }
    if u(f.index_root) + 1 != index_first + u(f.index_pages) {
        return bad(Rule::P3, "index_root is not index_first + index_pages - 1");
    }
    if index_first + u(f.index_pages) + 1 != u(pages) {
        return bad(Rule::P3, "the sections do not tile the object's pages");
    }
    // Counts.
    if f.entries < u(f.key_pages)
        || f.entries > MAX_ENTRIES as u64 * u(f.key_pages)
        || f.distinct_keys == 0
        || f.distinct_keys > f.entries
        || f.tombstones > f.entries
    {
        return bad(
            Rule::P4,
            "entries, distinct_keys or tombstones out of range",
        );
    }
    // The builder adds each entry's key length. `table_cache::full_estimate`
    // sizes a table by the mean, `raw_key_bytes / entries`.
    if f.raw_key_bytes > f.entries.saturating_mul(MAX_KEY_LEN as u64) {
        return bad(Rule::P4, "raw_key_bytes above entries x 1,024");
    }
    // Keys and seqs.
    if f.smallest > f.largest {
        return bad(Rule::P4, "smallest is above largest");
    }
    if usize::from(f.tcp_len) != common_prefix(&f.smallest, &f.largest) {
        return bad(
            Rule::P4,
            "tcp_len is not the common prefix of smallest and largest",
        );
    }
    if f.min_seq > f.max_seq || f.max_seq > MAX_SEQ {
        return bad(Rule::P4, "min_seq above max_seq, or max_seq above MAX_SEQ");
    }
    // (C, O) and the class byte totals.
    if usize::from(f.inline_max) > INLINE_LIMIT || f.old_inline_max > f.inline_max {
        return bad(
            Rule::P4,
            "inline_max above 2,048 or old_inline_max above inline_max",
        );
    }
    let run_pages = u(f.group_pages - f.key_pages);
    if f.run_value_bytes > run_pages * PAGE_SIZE as u64
        || (f.run_value_bytes == 0) != (run_pages == 0)
    {
        return bad(Rule::P4, "run_value_bytes does not fit the run pages");
    }
    if f.large_value_bytes > u(f.large_pages) * PAGE_SIZE as u64
        || (f.large_value_bytes == 0) != (f.large_pages == 0)
    {
        return bad(Rule::P4, "large_value_bytes does not fit the large pages");
    }
    if f.run_value_bytes
        .checked_add(f.large_value_bytes)
        .is_none_or(|s| s > f.raw_value_bytes)
    {
        return bad(
            Rule::P4,
            "run_value_bytes + large_value_bytes above raw_value_bytes",
        );
    }
    Ok(f)
}

/// Slice CB (design 06 §3.3): the footer's codec fields and directory
/// (`dict_count` already bounded by 8, the bytes after the directory
/// checked zero), with the rules that need no other field: F10
/// (`codec_mask` 0 implies every codec field 0; only bit 1 may be set),
/// F11 (`dict_count` 0 exactly when `dict_pages` 0, `dict_pages ≤ 128`,
/// a dictionary needs the mask) and F13 (the entries tile the region in
/// order from page 0 to `dict_pages`, `1 ≤ len ≤ 65,535`, distinct ids).
/// F12 and F16 are checked with the tiling.
fn parse_footer_codec(
    b: &PageBuf,
    dict_count: usize,
) -> std::result::Result<FooterCodec, (crate::verify::Rule, &'static str)> {
    use crate::verify::Rule;
    let codec_mask = b[F_CODEC_MASK];
    let c = FooterCodec {
        dict_first: le32(b, F_DICT_FIRST),
        dict_pages: le32(b, F_DICT_PAGES),
        codec_mask,
        packed_raw_bytes: le64(b, F_PACKED_RAW),
        dicts: (0..dict_count)
            .map(|i| {
                let at = F_DICT_DIR + DICT_ENTRY_LEN * i;
                DictEntry {
                    dict_id: le64(b, at),
                    first: le32(b, at + 8),
                    len: le32(b, at + 12),
                }
            })
            .collect(),
    };
    if codec_mask & !crate::page::CODEC_MASK_SIMDLZ != 0 {
        return Err((Rule::F10, "codec_mask has a bit other than bit 1 (F10)"));
    }
    if codec_mask == 0
        && (c.dict_first != 0 || c.dict_pages != 0 || dict_count != 0 || c.packed_raw_bytes != 0)
    {
        return Err((Rule::F10, "codec_mask 0 with a non-zero codec field (F10)"));
    }
    if (dict_count == 0) != (c.dict_pages == 0) || c.dict_pages > MAX_DICT_PAGES {
        return Err((
            Rule::F11,
            "dict_count 0 without dict_pages 0, or dict_pages above 128 (F11)",
        ));
    }
    // F13: in order, from page 0, each `ceil(len / 4,096)` pages, ending at
    // `dict_pages` (at most 8 × 16 pages: no sum overflows).
    let mut next = 0u32;
    for (i, d) in c.dicts.iter().enumerate() {
        if d.len == 0 || d.len as usize > crate::compress::MAX_DICT_LEN {
            return Err((Rule::F13, "a dictionary len outside 1..=65,535 (F13)"));
        }
        if d.first != next {
            return Err((
                Rule::F13,
                "the directory does not tile the dictionary region (F13)",
            ));
        }
        next += d.len.div_ceil(PAGE_SIZE as u32);
        if c.dicts[..i].iter().any(|e| e.dict_id == d.dict_id) {
            return Err((Rule::F13, "two directory entries share a dict_id (F13)"));
        }
    }
    if next != c.dict_pages {
        return Err((Rule::F13, "the directory does not end at dict_pages (F13)"));
    }
    Ok(c)
}

/// Slice 049a, design 05 §2.3 rules 1, 3 and 8's footer bounds, on a
/// flagged footer's fields: `rd_pages >= 1`, `rd_fragments >= 1`,
/// `rd_seqs >= rd_fragments`; with `cap = rd_pages × 4,064`,
/// `rd_fragments × 11`, `rd_seqs × 8` and `rd_key_bytes` each at most
/// `cap`, and `rd_key_bytes + 8 rd_seqs + 3 rd_fragments <= cap` (in
/// `u64`, which cannot overflow: each term is checked against `cap <
/// 2^44` first); `1 <= rd_min_seq <= rd_max_seq <= MAX_SEQ`.
fn check_footer_rd(rd: &FooterRd) -> std::result::Result<(), &'static str> {
    if rd.pages == 0 || rd.fragments == 0 || rd.seqs < rd.fragments {
        return Err(
            "range tombstones: rd_pages or rd_fragments is 0, or rd_seqs below rd_fragments",
        );
    }
    let cap = u64::from(rd.pages) * RD_USED_MAX as u64;
    let (frags, seqs) = (u64::from(rd.fragments), u64::from(rd.seqs));
    if frags * RD_MIN_RECORD > cap
        || seqs * 8 > cap
        || rd.key_bytes > cap
        || rd.key_bytes + 8 * seqs + 3 * frags > cap
    {
        return Err("range tombstones: the totals do not fit rd_pages");
    }
    if rd.min_seq == 0 || rd.min_seq > rd.max_seq || rd.max_seq > MAX_SEQ {
        return Err("range tombstones: not 1 <= rd_min_seq <= rd_max_seq <= MAX_SEQ");
    }
    Ok(())
}

/// Slice 049a (design 05 §2.2, rule 11, decision 2): a footer with
/// `entries = 0` has the flag set; every field §2.2 lists is zero, and so
/// are `filter_hash` (`hash`) and `filter_millibits_per_key`; the tiling is
/// the section then the footer (`large_first = filter_first = 0`,
/// `index_first = rd_pages`, `index_pages = index_root = 0`); `(C, O)` as
/// any footer's.
fn check_entry_free(
    f: Footer,
    hash: u8,
    pages: u32,
) -> std::result::Result<Footer, (crate::verify::Rule, &'static str)> {
    use crate::verify::Rule;
    let Some(rd) = &f.rd else {
        return Err((Rule::P2, "entries is 0 in a table without range tombstones"));
    };
    let fields = [
        u64::from(f.key_pages),
        u64::from(f.group_pages),
        u64::from(f.large_pages),
        u64::from(f.filter_pages_per_plane),
        u64::from(f.filter_blocks),
        u64::from(f.filter_millibits_per_key),
        u64::from(f.filter_planes),
        u64::from(hash),
        u64::from(f.index_levels),
        u64::from(f.index_pages),
        u64::from(f.index_root),
        f.distinct_keys,
        f.tombstones,
        f.min_seq,
        f.max_seq,
        f.raw_key_bytes,
        f.raw_value_bytes,
        f.smallest.len() as u64,
        f.largest.len() as u64,
        u64::from(f.tcp_len),
        f.run_value_bytes,
        f.large_value_bytes,
        // IL2 (P2): an entry-free table is never an ILV table (the bit is
        // `ilv_map_pages > 0`, checked first).
        u64::from(f.ilv_map_pages),
    ];
    if fields.iter().any(|&v| v != 0) {
        return Err((
            Rule::P2,
            "entries is 0 with a non-zero key, filter, index, count or seq field",
        ));
    }
    // Slice CB (F17): no codec field.
    let codec = [
        u64::from(f.codec.dict_first),
        u64::from(f.codec.dict_pages),
        f.codec.dicts.len() as u64,
        u64::from(f.codec.codec_mask),
        f.codec.packed_raw_bytes,
    ];
    if codec.iter().any(|&v| v != 0) {
        return Err((Rule::F17, "entries is 0 with a non-zero codec field (F17)"));
    }
    if f.large_first != 0
        || f.filter_first != 0
        || f.index_first != rd.pages
        || u64::from(rd.pages) + 1 != u64::from(pages)
    {
        return Err((
            Rule::P2,
            "entries is 0 and the section and the footer do not tile the object",
        ));
    }
    if usize::from(f.inline_max) > INLINE_LIMIT || f.old_inline_max > f.inline_max {
        return Err((
            Rule::P4,
            "inline_max above 2,048 or old_inline_max above inline_max",
        ));
    }
    Ok(f)
}

// ───────────────────────────── writing ─────────────────────────────

/// Where a table's pages go, append-only, in logical page order (design 03
/// §1.5). An error poisons the build: the builder returns it and must not
/// be used again.
pub trait PageSink {
    /// Appends one page as the next logical page.
    fn append(&mut self, page: &PageBuf) -> Result<()>;

    /// Appends `pages` as the next logical pages, in order. The builder
    /// hands over closed groups in runs of at least [`DRAIN_PAGES`] pages,
    /// the large region in runs of at most 1 MiB, and the filter and each
    /// index level whole, so a file sink makes one write per run. By
    /// default, `append` per page.
    fn append_pages(&mut self, pages: &[PageBuf]) -> Result<()> {
        pages.iter().try_for_each(|p| self.append(p))
    }

    /// Called once, after the footer: a file sink syncs here.
    fn finish(&mut self) -> Result<()>;
}

/// The builder hands closed groups to its sink once they hold this many
/// pages (64 KiB), so a sink sees runs of pages rather than single pages
/// even when every group is one key page. Bounded, so the builder's memory
/// stays flat.
pub const DRAIN_PAGES: usize = 16;

/// A sink that keeps the pages in memory (a frozen run's frames, tests).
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

/// The caller's budget for what a builder buffers (decision "G3 scope":
/// large values given as bytes are buffered and charged to the background
/// share; slice MEM-2: those a compaction leaves in its inputs, or a flush in
/// its memtable, are not). The builder calls `set` with its buffered bytes whenever they change, and
/// `set(0)` when it is finished or dropped.
pub trait BuildCharge: Send + std::fmt::Debug {
    fn set(&mut self, bytes: u64);
}

/// IL3 test hook ([`Table2Builder::page_buffer`]): the page buffer of a
/// table builder, in pages.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageBufferStats {
    /// Pages held now.
    pub len: usize,
    /// The buffer's capacity now.
    pub capacity: usize,
    /// The largest `len` since the builder was created (inside an `add`
    /// too, before its drain).
    pub peak: usize,
}

/// What a finished build returns besides its sink.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table2Meta {
    pub identity: ObjectIdentity,
    /// The object's page count (`AddTable2.pages`): the footer is page
    /// `pages − 1`.
    pub pages: u32,
    pub footer: Footer,
    /// Slice 049a: the table's fragments, when it has any.
    pub range_dels: Option<Arc<FragList>>,
}

/// Calls its argument with each distinct key's `key_hash`: the filter's
/// input (slice 040 review, change 2).
type KeyHashes<'f> = dyn FnMut(&mut dyn FnMut(u64)) + 'f;

/// Hashes per chunk of [`Hashes`]: 64 KiB.
const HASH_CHUNK: usize = 8192;

/// The distinct keys' `key_hash`es, in fixed chunks (as slice 028's
/// `HashChunks`): the buffer grows one chunk at a time.
#[derive(Debug, Default)]
struct Hashes {
    chunks: Vec<Vec<u64>>,
}

impl Hashes {
    fn push(&mut self, h: u64) {
        match self.chunks.last_mut() {
            Some(c) if c.len() < HASH_CHUNK => c.push(h),
            _ => {
                let mut c = Vec::with_capacity(HASH_CHUNK);
                c.push(h);
                self.chunks.push(c);
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.chunks.iter().flatten().copied()
    }

    /// The bytes the chunks hold.
    fn held_bytes(&self) -> u64 {
        (self.chunks.len() * HASH_CHUNK * size_of::<u64>()
            + self.chunks.capacity() * size_of::<Vec<u64>>()) as u64
    }

    /// What the charge holds while adding: [`Hashes::held_bytes`], plus
    /// the next chunk when the next `push` allocates it, so that the charge
    /// covers a chunk before it exists (ruling 6).
    fn memory_bytes(&self) -> u64 {
        let ahead = match self.chunks.last() {
            Some(c) if c.len() < HASH_CHUNK => 0,
            _ => HASH_CHUNK * size_of::<u64>(),
        };
        self.held_bytes() + ahead as u64
    }
}

/// Gives `charge` `now`, when it is not what it holds.
fn set_charge(charge: &mut Option<Box<dyn BuildCharge>>, charged: &mut u64, now: u64) {
    if now != *charged
        && let Some(c) = charge.as_mut()
    {
        c.set(now);
        *charged = now;
    }
}

/// Index level 0, in columns: entry `i` is key page `i`'s last `(key,
/// seq)` (the key is `keys[ends[i-1]..ends[i]]`, `ends[-1] = 0`), its
/// logical page, `run` and `front`. Written by the builder; kept resident
/// by the reader (the fence's entries), which fills the key columns from
/// the index pages' verification pass.
#[derive(Debug, Default)]
struct Level0 {
    keys: Vec<u8>,
    ends: Vec<usize>,
    seqs: Vec<Seq>,
    pages: Vec<u32>,
    runs: Vec<u8>,
    fronts: Vec<u8>,
    /// Slice 047 (V): per key page of an open table, the checksum (K1) of
    /// the bytes that last passed every rule and the level 0 check; 0 when
    /// none has. Empty in a builder's level 0.
    verified: Box<[AtomicU64]>,
    /// IL2 (design 06 §I.2.5): on a Full ILV table, per key page, the byte
    /// offset of its get-map record relative to the map section's start
    /// (exactly `key_pages` slots, built at open by the M-checks, never
    /// persisted). Empty on a runs table, a shell and a builder's level 0.
    ilv_offsets: Vec<u32>,
}

impl Level0 {
    fn push(&mut self, key: &[u8], seq: Seq, page: u32, run: u8, front: u8) {
        self.keys.extend_from_slice(key);
        self.ends.push(self.keys.len());
        self.seqs.push(seq);
        self.pages.push(page);
        self.runs.push(run);
        self.fronts.push(front);
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline]
    fn key(&self, i: usize) -> &[u8] {
        let start = match i.checked_sub(1) {
            Some(p) => self.ends.get(p).copied().unwrap_or(0),
            None => 0,
        };
        let end = self.ends.get(i).copied().unwrap_or(start);
        self.keys.get(start..end).unwrap_or_default()
    }

    /// The bytes the columns hold, by capacity.
    fn memory_bytes(&self) -> u64 {
        (self.keys.capacity()
            + self.ends.capacity() * size_of::<usize>()
            + self.seqs.capacity() * size_of::<Seq>()
            + self.pages.capacity() * size_of::<u32>()
            + self.runs.capacity()
            + self.fronts.capacity()
            + self.verified.len() * size_of::<AtomicU64>()
            + self.ilv_offsets.capacity() * size_of::<u32>()) as u64
    }
}

impl FenceKeys for Level0 {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn key(&self, i: usize) -> &[u8] {
        Level0::key(self, i)
    }

    #[inline]
    fn seq(&self, i: usize) -> Seq {
        self.seqs.get(i).copied().unwrap_or(0)
    }
}

/// The footer's counters, as the entries arrive.
#[derive(Debug, Default, Clone)]
struct Stats {
    entries: u64,
    distinct_keys: u64,
    tombstones: u64,
    min_seq: Seq,
    max_seq: Seq,
    raw_key_bytes: u64,
    raw_value_bytes: u64,
    run_value_bytes: u64,
    large_value_bytes: u64,
}

/// The table v2 builder: entries in internal order (user key ascending,
/// seq descending), as `GroupBuilder::add` takes them.
#[derive(Debug)]
pub struct Table2Builder<S: PageSink> {
    sink: Option<S>,
    options: Table2Options,
    identity: ObjectIdentity,
    seed: u64,
    kernels: &'static Kernels,
    /// `None` only once `finish` took it.
    groups: Option<GroupBuilder>,
    hashes: Hashes,
    /// Whether `add` keeps each distinct key's hash in `hashes`; not when
    /// the caller gives them at the end ([`Table2Builder::without_hashes`]).
    keep_hashes: bool,
    level0: Level0,
    stats: Stats,
    smallest: Vec<u8>,
    charge: Option<Box<dyn BuildCharge>>,
    /// The bytes last given to `charge`.
    charged: u64,
    poisoned: bool,
    /// Slice 049a: the table's range tombstones ([`Table2Builder::range_dels`]),
    /// canonical and not empty.
    range_dels: Option<Arc<FragList>>,
    /// Slice CB (§3.3): the dictionary of slot 1
    /// ([`Table2Builder::set_dictionary`]) and its `dict_id`.
    dict: Option<(Vec<u8>, u64)>,
    /// Slice CB (F16): the sum of `raw_len` over the packed values added;
    /// non-zero exactly when one was (`raw_len ≥ 2`, F6).
    packed_raw_bytes: u64,
}

impl<S: PageSink> Table2Builder<S> {
    /// `InvalidArgument` when `options.groups` is out of range. Builds with
    /// the process-wide kernels.
    pub fn new(sink: S, options: Table2Options, identity: ObjectIdentity) -> Result<Self> {
        Self::with_kernels(sink, options, identity, gluon_simd::kernels())
    }

    /// As [`Table2Builder::new`], building with `kernels`. Every level
    /// writes the same bytes.
    pub fn with_kernels(
        sink: S,
        options: Table2Options,
        identity: ObjectIdentity,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let groups = GroupBuilder::with_kernels(options.groups, identity, kernels)?;
        Ok(Table2Builder {
            sink: Some(sink),
            options,
            identity,
            seed: identity.seed(),
            kernels,
            groups: Some(groups),
            hashes: Hashes::default(),
            keep_hashes: true,
            level0: Level0::default(),
            stats: Stats::default(),
            smallest: Vec::new(),
            charge: None,
            charged: 0,
            poisoned: false,
            range_dels: None,
            dict: None,
            packed_raw_bytes: 0,
        })
    }

    /// Keeps no key hash while adding (slice 040 review, change 2): the
    /// caller gives the distinct keys' `key_hash`es at the end, through
    /// [`Table2Builder::finish_with_key_hashes`], as a flush does from its
    /// memtable (slice 028), so the builder holds no 8 bytes per key.
    /// Before the first `add`.
    pub fn without_hashes(mut self) -> Self {
        self.keep_hashes = false;
        self.recharge();
        self
    }

    /// Slice 049a: the table's range tombstones, before `finish`. The list
    /// must be canonical (`FragList::is_canonical`), else `InvalidArgument`
    /// (the build poisoned). An empty list is no list.
    ///
    /// The list is held, not copied; its section is written at `finish`,
    /// after the filter and before the index (decision 1). A later call
    /// replaces it.
    pub fn range_dels(&mut self, frags: Arc<FragList>) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        if frags.is_empty() {
            self.range_dels = None;
            return Ok(());
        }
        if !frags.is_canonical() {
            self.poisoned = true;
            return Err(invalid(
                "range tombstones that are not canonical (touching fragments with equal lists)",
            ));
        }
        self.range_dels = Some(frags);
        Ok(())
    }

    /// Slice CB (C5, design 06 §3.3, §4.3): the table's dictionary, the
    /// decoder bytes (`EncoderDict::as_bytes()`, `1..=65,535` B; F13). It
    /// becomes directory slot 1: its pages are the dictionary region,
    /// written between the large region and the filter (F12), its
    /// `dict_id` is XXH3-64(`bytes`, `SEED_FILE`) (F14), and every key page
    /// that holds a packed value gets `dict` = 1 and `aux` = the id's low
    /// 32 bits. Called before the first `add` or `add_packed`, at most
    /// once; otherwise, or for an empty or over-long dictionary,
    /// `InvalidArgument` and the build is poisoned.
    pub fn set_dictionary(&mut self, bytes: &[u8]) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let why = if self.stats.entries > 0 {
            Some("after the first entry")
        } else if self.dict.is_some() {
            Some("a second time")
        } else if bytes.is_empty() || bytes.len() > crate::compress::MAX_DICT_LEN {
            Some("of a length outside 1..=65,535")
        } else {
            None
        };
        if let Some(why) = why {
            self.poisoned = true;
            return Err(invalid(format!("set_dictionary {why}")));
        }
        let id = crate::coding::xxh3(bytes, crate::coding::SEED_FILE);
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        if let Err(e) = groups.set_dict(1, id) {
            self.poisoned = true;
            return Err(e);
        }
        self.dict = Some((bytes.to_vec(), id));
        self.recharge();
        Ok(())
    }

    /// Slice CB (C5, design 06 §3.1, §3.3): appends one packed value, as
    /// `GroupBuilder::add_packed` places it (by its stored length: kind 2
    /// at or under the entry's cutoff, kind 5 above). `stored` is
    /// `varint raw_len` then one simdlz block v1, encoded with the table's
    /// dictionary when [`Table2Builder::set_dictionary`] gave one, else
    /// with none. The footer counts it as the table holds it: `stored.len()`
    /// in `raw_value_bytes` (and in `run_value_bytes` for kind 5) (F15),
    /// `raw_len` in `packed_raw_bytes` (F16), and codec 1 in `codec_mask`.
    /// `InvalidArgument` (the builder unchanged) for a `stored` whose
    /// `raw_len` fails F6 or whose length is outside `2..=65,535`.
    pub fn add_packed(&mut self, key: &[u8], seq: Seq, stored: &[u8]) -> Result<()> {
        self.add_packed_original(key, seq, seq, stored)
    }

    /// Slice CE (C9b): [`Table2Builder::add_packed`] of an entry stored at
    /// `seq` whose original seq is `original` (as
    /// [`Table2Builder::add_original`]).
    pub(crate) fn add_packed_original(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        stored: &[u8],
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        // F6 on the varint, before the group builder sees the value.
        let (raw_len, _) = crate::compress::parse_raw_len(stored)
            .map_err(|e| invalid(format!("add_packed: {e}")))?;
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        groups.add_packed(key, seq, stored)?;
        self.packed_raw_bytes += raw_len as u64;
        self.account(key, seq, original, stored.len())
    }

    /// Slice CE (C9b): whether a `Value` entry `(key, seq)` of `len`
    /// stored bytes (`packed` or raw) would close the open group before
    /// it is added (`GroupBuilder::would_close`). Changes nothing.
    pub(crate) fn would_close(&self, key: &[u8], seq: Seq, len: usize, packed: bool) -> bool {
        self.groups
            .as_ref()
            .is_some_and(|g| g.would_close(key, seq, len, packed))
    }

    /// Slice CE (C9b): closes the open group before the entry `(key,
    /// seq)`, which must be the next one added (`GroupBuilder::close_open`).
    pub(crate) fn close_group(&mut self, key: &[u8], seq: Seq) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        if let Err(e) = groups.close_open(key, seq) {
            self.poisoned = true;
            return Err(e);
        }
        Ok(())
    }

    /// Slice CE (C9b): the ordinal of the open group (the key pages closed
    /// so far).
    pub(crate) fn open_group(&self) -> u64 {
        self.groups.as_ref().map_or(0, GroupBuilder::closed_groups)
    }

    /// Charges the builder's buffered bytes to `charge` from now on.
    pub fn charged(mut self, charge: Box<dyn BuildCharge>) -> Self {
        let now = self.buffered_bytes();
        let mut charge = charge;
        charge.set(now);
        self.charge = Some(charge);
        self.charged = now;
        self
    }

    /// Appends one entry; the rules and errors of `GroupBuilder::add`. A
    /// rejected `add` leaves the builder unchanged. A sink error is
    /// returned and poisons the builder.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        self.add_original(key, seq, seq, kind, value)
    }

    /// Slice 060 (§2.1, ruling R2 (i)): [`Table2Builder::add`] of an entry
    /// stored at `seq` whose original seq is `original` (`seq` is 0 for a
    /// version a bottom compaction zeroed, else `original`). The footer's
    /// `min_seq` is the smallest stored seq, its `max_seq` the largest
    /// original seq: an upper bound on the writes the table holds, which
    /// the 049e skip, open's F2 check and repair's WAL floor rely on.
    pub(crate) fn add_original(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        kind: Kind,
        value: &[u8],
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        groups.add(key, seq, kind, value)?;
        self.account(key, seq, original, value.len())
    }

    /// Slice MEM-2: [`Table2Builder::add_original`] of a large value of a
    /// compaction's input or a flush's memtable, which stays there until
    /// `finish` copies it.
    #[cold]
    pub(crate) fn add_large_original(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        large: &LargeSource,
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        groups.add_large(key, seq, large)?;
        self.account(key, seq, original, large.len())
    }

    /// The footer's totals for the entry just added (`value_len` bytes as
    /// the table holds them: F15), then the drain and the charge.
    #[inline]
    fn account(&mut self, key: &[u8], seq: Seq, original: Seq, value_len: usize) -> Result<()> {
        let Some(groups) = self.groups.as_mut() else {
            return Err(Error::Poisoned);
        };
        let value_len = value_len as u64;
        // `groups.add` bounded `seq`; the original is at least it.
        let original = original.max(seq).min(MAX_SEQ);
        let st = &mut self.stats;
        if st.entries == 0 {
            self.smallest.extend_from_slice(key);
            st.min_seq = seq;
            st.max_seq = original;
        }
        st.entries += 1;
        st.min_seq = st.min_seq.min(seq);
        st.max_seq = st.max_seq.max(original);
        st.raw_key_bytes += key.len() as u64;
        st.raw_value_bytes += value_len;
        match groups.last_class() {
            ValueKind::Tombstone => st.tombstones += 1,
            // Slice CB (F15): a kind 5 value's stored bytes are a `rend`
            // step.
            ValueKind::Run | ValueKind::PackedRun => st.run_value_bytes += value_len,
            ValueKind::Large => st.large_value_bytes += value_len,
            ValueKind::Inline | ValueKind::PackedValue => {}
        }
        if !groups.last_same_key() {
            st.distinct_keys += 1;
            if self.keep_hashes {
                self.hashes.push(key_hash(key));
            }
        }
        self.drain()?;
        self.recharge();
        Ok(())
    }

    /// Hands the closed groups to the sink once they hold at least
    /// [`DRAIN_PAGES`] pages (one `append_pages` call for them all), and
    /// keeps their level 0 entries.
    fn drain(&mut self) -> Result<()> {
        let (Some(groups), Some(sink)) = (self.groups.as_mut(), self.sink.as_mut()) else {
            return Err(Error::Poisoned);
        };
        if groups.closed_pages() >= DRAIN_PAGES
            && let Err(e) = groups.drain_closed(&mut |p| sink.append_pages(p))
        {
            self.poisoned = true;
            return Err(e);
        }
        for r in groups.drain_refs() {
            self.level0
                .push(&r.last_key, r.last_seq, r.page, r.run, r.front);
        }
        Ok(())
    }

    /// Gives the charge the buffered bytes, when they changed.
    fn recharge(&mut self) {
        if self.charge.is_none() {
            return;
        }
        let now = self.buffered_bytes();
        set_charge(&mut self.charge, &mut self.charged, now);
    }

    /// Bytes the builder buffers now (the open group, large values it owns,
    /// filter hashes, index entries): what the charge holds. Computed after
    /// every entry, so always inlined.
    #[inline(always)]
    pub fn buffered_bytes(&self) -> u64 {
        let hashes = if self.keep_hashes {
            self.hashes.memory_bytes()
        } else {
            0
        };
        self.groups.as_ref().map_or(0, GroupBuilder::buffered_bytes)
            + hashes
            + self.level0.memory_bytes()
            + self.smallest.capacity() as u64
            + self.dict_bytes()
    }

    /// Slice CB: the dictionary the builder holds, by capacity.
    fn dict_bytes(&self) -> u64 {
        self.dict.as_ref().map_or(0, |(d, _)| d.capacity() as u64)
    }

    /// IL3 test hook (design 06 §I.4.3): the group builder's page buffer,
    /// in pages: its length now, its capacity now, and the largest length
    /// it has reached since the builder was created.
    #[doc(hidden)]
    pub fn page_buffer(&self) -> PageBufferStats {
        let (len, capacity, peak) = self
            .groups
            .as_ref()
            .map_or((0, 0, 0), GroupBuilder::page_buffer);
        PageBufferStats {
            len,
            capacity,
            peak,
        }
    }

    /// Closes the last group and appends the large region, the filter
    /// pages, the index pages and the footer, then calls
    /// [`PageSink::finish`]. `InvalidArgument` when no entry was added.
    pub fn finish(self) -> Result<(S, Table2Meta)> {
        self.finish_attributed().map_err(|e| e.error)
    }

    /// Slice MEM-2: [`Table2Builder::finish`], an error that came from
    /// reading a large value out of an input table naming that table.
    pub(crate) fn finish_attributed(self) -> std::result::Result<(S, Table2Meta), BuildError> {
        self.finish_inner(None)
    }

    /// As [`Table2Builder::finish`] for a builder made
    /// [`without_hashes`](Table2Builder::without_hashes): `key_hashes` calls
    /// its argument with the `key_hash` of each distinct user key added,
    /// once each (any order), and the filter is built from those, so the
    /// table's bytes are those of a builder that kept them.
    /// `InvalidArgument` when it gives another count than the keys added.
    pub fn finish_with_key_hashes(
        self,
        key_hashes: impl FnOnce(&mut dyn FnMut(u64)),
    ) -> Result<(S, Table2Meta)> {
        let mut once = Some(key_hashes);
        self.finish_inner(Some(&mut |each: &mut dyn FnMut(u64)| {
            if let Some(f) = once.take() {
                f(each);
            }
        }))
        .map_err(|e| e.error)
    }

    /// `key_hashes`: the caller's hashes (see `finish_with_key_hashes`),
    /// or `None` for those `add` kept.
    fn finish_inner(
        mut self,
        key_hashes: Option<&mut KeyHashes<'_>>,
    ) -> std::result::Result<(S, Table2Meta), BuildError> {
        if self.poisoned {
            return Err(Error::Poisoned.into());
        }
        let range_dels = self.range_dels.take();
        if self.stats.entries == 0 {
            return match range_dels {
                None => Err(invalid("finish with no entries").into()),
                Some(l) => Ok(self.finish_entry_free(l, key_hashes)?),
            };
        }
        if !self.keep_hashes && key_hashes.is_none() {
            return Err(invalid("a builder without hashes finishes with the key hashes").into());
        }
        let (Some(groups), Some(mut sink)) = (self.groups.take(), self.sink.take()) else {
            return Err(Error::Poisoned.into());
        };
        let largest = groups.last_key().to_vec();
        let k = self.kernels;
        let (id, seed) = (self.identity, self.seed);

        // The last groups, then the large region: owned values from their
        // own pieces, those left in an input table or a memtable through
        // one buffer. The groups' pages are freed once written, and the
        // charge falls to what is still held, plus that buffer, before the
        // buffer exists.
        let (mut region, large, ilv_map) = groups.finish_split()?;
        sink.append_pages(&region.pages)?;
        region.pages = Vec::new();
        let ref_keys: usize = region.refs.iter().map(|r| r.last_key.capacity()).sum();
        let with_buffer = self.buffered_bytes()
            + (region.refs.capacity() * size_of::<GroupRef>()
                + ref_keys
                + ilv_map.capacity()
                + large.memory_bytes()
                + large.copy_buffer_bytes()) as u64;
        set_charge(&mut self.charge, &mut self.charged, with_buffer);
        large.write(region.group_pages, id.object_id, seed, k, &mut |p| {
            sink.append_pages(p)
        })?;
        for r in &region.refs {
            self.level0
                .push(&r.last_key, r.last_seq, r.page, r.run, r.front);
        }
        let (key_pages, group_pages, large_pages) =
            (region.key_pages, region.group_pages, region.large_pages);
        drop(region);
        if self.level0.len() as u64 != u64::from(key_pages) {
            return Err(invalid("the key pages and their index entries disagree").into());
        }
        // What `finish` holds from here besides what it allocates next.
        let held = self.level0.memory_bytes()
            + self.smallest.capacity() as u64
            + ilv_map.capacity() as u64
            + self.dict_bytes();

        // Slice CB (§3.3, F12, §I.8): the dictionary region, between the
        // large region and the filter: the dictionary's bytes zero-padded
        // to whole pages, no trailers. Written only when a packed value
        // was added (F11: a dictionary needs `codec_mask`, which needs a
        // codec-1 key page).
        let packed = self.packed_raw_bytes > 0;
        let mut dict_pages = 0u32;
        let mut dicts = Vec::new();
        if let (true, Some((d, id))) = (packed, self.dict.as_ref()) {
            for chunk in d.chunks(PAGE_SIZE) {
                let mut page = [0u8; PAGE_SIZE];
                page[..chunk.len()].copy_from_slice(chunk);
                sink.append(&page)?;
                dict_pages += 1;
            }
            dicts.push(DictEntry {
                dict_id: *id,
                first: 0,
                // At most 65,535 (`set_dictionary`).
                len: d.len() as u32,
            });
        }
        let dict_first = if dict_pages > 0 {
            group_pages
                .checked_add(large_pages)
                .ok_or_else(|| invalid("the table passes 2^32 pages"))?
        } else {
            0
        };

        // The filter: one plane, charged before its pages exist.
        let mb = self.options.filter_millibits_per_key;
        let blocks = u128::from(self.stats.distinct_keys) * u128::from(mb);
        let n_blocks = u32::try_from(blocks.div_ceil(256_000).max(1))
            .map_err(|_| invalid("the filter passes 2^32 blocks"))?;
        let filter_first = u64::from(group_pages) + u64::from(large_pages) + u64::from(dict_pages);
        let filter_bytes = u64::from(n_blocks.div_ceil(FILTER_SLOTS_PER_PLANE)) * PAGE_SIZE as u64;
        let now = held + self.hashes.held_bytes() + filter_bytes;
        set_charge(&mut self.charge, &mut self.charged, now);
        let mut filter = match key_hashes {
            None => filter_pages(n_blocks, &mut |each| self.hashes.iter().for_each(each)),
            Some(given) => {
                let mut count = 0u64;
                let filter = filter_pages(n_blocks, &mut |each| {
                    given(&mut |h| {
                        count += 1;
                        each(h);
                    })
                });
                if count != self.stats.distinct_keys {
                    return Err(invalid(format!(
                        "{count} key hashes given for {} distinct keys",
                        self.stats.distinct_keys
                    ))
                    .into());
                }
                filter
            }
        };
        let ppp = filter.len() as u64;
        let fits = |p: u64| u32::try_from(p).map_err(|_| invalid("the table passes 2^32 pages"));
        for (q, page) in filter.iter_mut().enumerate() {
            let no = fits(filter_first + q as u64)?;
            seal(page, id.object_id, no, PAGE_TYPE_FILTER, seed, k);
        }
        sink.append_pages(&filter)?;
        drop(filter);
        self.hashes = Hashes::default();
        set_charge(&mut self.charge, &mut self.charged, held);

        // Slice 049a (decision 1): the range-tombstone section, between the
        // filter and the index.
        let rd_first = fits(filter_first + ppp)?;
        let rd = match &range_dels {
            Some(l) => {
                let (charge, charged) = (&mut self.charge, &mut self.charged);
                let rd = write_section(&mut sink, l, rd_first, id, k, &mut |b| {
                    set_charge(charge, charged, held + b)
                })?;
                set_charge(&mut self.charge, &mut self.charged, held);
                Some(rd)
            }
            None => None,
        };

        // IL3 (design 06 §I.2.4, §I.4.1 step 6): an ILV table's get map,
        // between the range-tombstone section and the index.
        let map_first = fits(u64::from(rd_first) + u64::from(rd.map_or(0, |r| r.pages)))?;
        let mut ilv_map_pages = 0u32;
        if !ilv_map.is_empty() {
            let pages = encode_ilv_map(&ilv_map, map_first, &id)?;
            set_charge(
                &mut self.charge,
                &mut self.charged,
                held + (pages.len() * PAGE_SIZE) as u64,
            );
            sink.append_pages(&pages)?;
            ilv_map_pages = fits(pages.len() as u64)?;
            drop(pages);
            set_charge(&mut self.charge, &mut self.charged, held);
        }
        drop(ilv_map);

        // The index, level 0 to the root; the charge follows its builders.
        let index_first = fits(u64::from(map_first) + u64::from(ilv_map_pages))?;
        let (charge, charged) = (&mut self.charge, &mut self.charged);
        let (index_pages, index_levels) = write_index(
            &mut sink,
            &self.level0,
            self.options.groups,
            id,
            k,
            index_first,
            &mut |b| set_charge(charge, charged, held + b),
        )?;
        let index_end = u64::from(index_first) + u64::from(index_pages);
        let pages = fits(index_end + 1)?;

        let st = &self.stats;
        let footer = Footer {
            object_id: id.object_id,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
            key_pages,
            group_pages,
            large_first: group_pages,
            large_pages,
            filter_first: fits(filter_first)?,
            filter_pages_per_plane: fits(ppp)?,
            filter_blocks: n_blocks,
            filter_millibits_per_key: mb,
            filter_planes: 1,
            index_levels,
            index_first,
            index_pages,
            index_root: fits(index_end - 1)?,
            entries: st.entries,
            distinct_keys: st.distinct_keys,
            tombstones: st.tombstones,
            min_seq: st.min_seq,
            max_seq: st.max_seq,
            raw_key_bytes: st.raw_key_bytes,
            raw_value_bytes: st.raw_value_bytes,
            // Both keys are at most 1,024 bytes.
            tcp_len: common_prefix(&self.smallest, &largest) as u16,
            run_value_bytes: st.run_value_bytes,
            large_value_bytes: st.large_value_bytes,
            inline_max: self.options.groups.inline_max as u16,
            old_inline_max: self.options.groups.old_inline_max as u16,
            smallest: std::mem::take(&mut self.smallest),
            largest,
            rd,
            // IL3: non-zero exactly on an ILV table (P2).
            ilv_map_pages,
            // Slice CB (§3.3): all 0 on a codec-0 table (F10).
            codec: FooterCodec {
                dict_first,
                dict_pages,
                codec_mask: if packed {
                    crate::page::CODEC_MASK_SIMDLZ
                } else {
                    0
                },
                packed_raw_bytes: self.packed_raw_bytes,
                dicts,
            },
        };
        let page = encode_footer(&footer, pages - 1, seed, k);
        sink.append(&page)?;
        sink.finish()?;
        if let Some(mut c) = self.charge.take() {
            c.set(0);
        }
        Ok((
            sink,
            Table2Meta {
                identity: id,
                pages,
                footer,
                range_dels,
            },
        ))
    }

    /// Slice 049a (decision 2): a table with range tombstones `l` and no
    /// entry: the section, then the footer, whose fields §2.2 lists are
    /// zero (no groups, filter or index), `index_first = rd_pages` and
    /// `(C, O)` the writer's. Caller-given key hashes must be none.
    fn finish_entry_free(
        mut self,
        l: Arc<FragList>,
        key_hashes: Option<&mut KeyHashes<'_>>,
    ) -> Result<(S, Table2Meta)> {
        if !self.keep_hashes && key_hashes.is_none() {
            return Err(invalid(
                "a builder without hashes finishes with the key hashes",
            ));
        }
        if let Some(given) = key_hashes {
            let mut count = 0u64;
            given(&mut |_| count += 1);
            if count != 0 {
                return Err(invalid(format!(
                    "{count} key hashes given for a table with no entries"
                )));
            }
        }
        let (Some(groups), Some(mut sink)) = (self.groups.take(), self.sink.take()) else {
            return Err(Error::Poisoned);
        };
        drop(groups);
        let (id, seed, k) = (self.identity, self.seed, self.kernels);
        let (charge, charged) = (&mut self.charge, &mut self.charged);
        let rd = write_section(&mut sink, &l, 0, id, k, &mut |b| {
            set_charge(charge, charged, b)
        })?;
        let pages = rd
            .pages
            .checked_add(1)
            .ok_or_else(|| invalid("the table passes 2^32 pages"))?;
        let c = self.options.groups;
        let footer = Footer {
            object_id: id.object_id,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
            key_pages: 0,
            group_pages: 0,
            large_first: 0,
            large_pages: 0,
            filter_first: 0,
            filter_pages_per_plane: 0,
            filter_blocks: 0,
            filter_millibits_per_key: 0,
            filter_planes: 0,
            index_levels: 0,
            index_first: rd.pages,
            index_pages: 0,
            index_root: 0,
            entries: 0,
            distinct_keys: 0,
            tombstones: 0,
            min_seq: 0,
            max_seq: 0,
            raw_key_bytes: 0,
            raw_value_bytes: 0,
            tcp_len: 0,
            run_value_bytes: 0,
            large_value_bytes: 0,
            inline_max: c.inline_max as u16,
            old_inline_max: c.old_inline_max as u16,
            smallest: Vec::new(),
            largest: Vec::new(),
            rd: Some(rd),
            ilv_map_pages: 0,
            // F17: an entry-free footer has every codec field 0.
            codec: FooterCodec::default(),
        };
        let page = encode_footer(&footer, pages - 1, seed, k);
        sink.append(&page)?;
        sink.finish()?;
        if let Some(mut c) = self.charge.take() {
            c.set(0);
        }
        Ok((
            sink,
            Table2Meta {
                identity: id,
                pages,
                footer,
                range_dels: Some(l),
            },
        ))
    }
}

/// Slice 049a: appends the range-tombstone section of `l` (canonical, not
/// empty) to `sink` as logical pages `first..`, sealed (type 9), and
/// returns the footer's `rd` fields. `on_held` gets the bytes its pages
/// take before they are built, then 0.
fn write_section<S: PageSink>(
    sink: &mut S,
    l: &FragList,
    first: u32,
    id: ObjectIdentity,
    k: &Kernels,
    on_held: &mut dyn FnMut(u64),
) -> Result<FooterRd> {
    let too_big = || invalid("the range-tombstone section passes 2^32 pages or its totals u32");
    let n = l.len();
    let stream_len: u64 = (0..n)
        .map(|i| {
            let (s, e, q) = (l.start(i), l.end(i).unwrap_or_default(), l.seqs(i));
            (crate::coding::varint_len(s.len() as u64)
                + crate::coding::varint_len(e.len() as u64)
                + crate::coding::varint_len(q.len() as u64)
                + s.len()
                + e.len()
                + 8 * q.len()) as u64
        })
        .sum();
    let n_pages = u32::try_from(stream_len.div_ceil(RD_USED_MAX as u64)).map_err(|_| too_big())?;
    if first.checked_add(n_pages).is_none() {
        return Err(too_big());
    }
    let rd = FooterRd {
        pages: n_pages,
        fragments: u32::try_from(n).map_err(|_| too_big())?,
        seqs: u32::try_from(l.seq_count()).map_err(|_| too_big())?,
        min_seq: l.min_seq(),
        max_seq: l.max_seq(),
        key_bytes: l.key_bytes(),
    };
    on_held(u64::from(n_pages) * PAGE_SIZE as u64);
    let mut pages = section_pages(l, n_pages as usize);
    debug_assert_eq!(pages.len(), n_pages as usize);
    let seed = id.seed();
    for (i, page) in pages.iter_mut().enumerate() {
        seal(
            page,
            id.object_id,
            first + i as u32,
            PAGE_TYPE_RANGE_DEL,
            seed,
            k,
        );
    }
    sink.append_pages(&pages)?;
    drop(pages);
    on_held(0);
    Ok(rd)
}

impl<S: PageSink> Drop for Table2Builder<S> {
    fn drop(&mut self) {
        if let Some(mut c) = self.charge.take() {
            c.set(0);
        }
    }
}

/// Block a hash probes: `((h >> 32) × n_blocks) >> 32` (`GF1`'s).
#[inline]
fn block_of(h: u64, n_blocks: u32) -> u32 {
    (((h >> 32) * u64::from(n_blocks)) >> 32) as u32
}

/// The eight probe masks of a hash, one per word (`GF1`'s).
#[inline]
fn masks(h: u64) -> [u32; 8] {
    let x = h as u32;
    let mut m = [0u32; 8];
    for (mi, salt) in m.iter_mut().zip(SALT) {
        *mi = 1 << (x.wrapping_mul(salt) >> 27);
    }
    m
}

/// The `GF2` pages of one plane over the hashes `hashes` gives (not
/// sealed): block `b` is slot `b mod 126` of page `b / 126`, its 8 words
/// little-endian, so each slot's 32 bytes are `GF1`'s block bytes.
fn filter_pages(n_blocks: u32, hashes: &mut KeyHashes<'_>) -> Vec<PageBuf> {
    let per = FILTER_SLOTS_PER_PLANE;
    let ppp = n_blocks.div_ceil(per);
    let mut pages = vec![[0u8; PAGE_SIZE]; ppp as usize];
    for (q, b) in pages.iter_mut().enumerate() {
        let first = q as u32 * per;
        b[G_LAYOUT] = GF2_LAYOUT;
        b[G_HASH] = FILTER_HASH_XXH3;
        b[G_PLANES] = 1;
        b[G_PLANE] = 0;
        put32(b, G_N_BLOCKS, n_blocks);
        put32(b, G_FIRST_BLOCK, first);
        // At most 126.
        put16(b, G_SLOTS, per.min(n_blocks - first) as u16);
    }
    hashes(&mut |h| {
        let blk = block_of(h, n_blocks);
        let page = &mut pages[(blk / per) as usize];
        let at = G_SLOTS_AT + 32 * (blk % per) as usize;
        for (w, m) in masks(h).into_iter().enumerate() {
            let o = at + 4 * w;
            let v = le32(page, o) | m;
            put32(page, o, v);
        }
    });
    pages
}

const GF2_LAYOUT: u8 = 0x02;
const G_LAYOUT: usize = 0x00;
const G_HASH: usize = 0x01;
const G_PLANES: usize = 0x02;
const G_PLANE: usize = 0x03;
const G_N_BLOCKS: usize = 0x04;
const G_FIRST_BLOCK: usize = 0x08;
const G_SLOTS: usize = 0x0C;
const G_RESERVED: usize = 0x0E;
const G_SLOTS_AT: usize = 0x20;

/// Writes every index level from `index_first` (level 0 over `level0`,
/// then one entry per page of the level below, until a level has one page,
/// the root) through `GroupBuilder`'s index mode, which lays each page out
/// with the page kernels and cuts it by rules 1 to 3 of design 04 §1.4.
/// Returns the index's page count and levels. `on_held` gets the bytes the
/// index builders and their refs hold, as they change (the caller charges
/// them).
fn write_index<S: PageSink>(
    sink: &mut S,
    level0: &Level0,
    config: BuilderConfig,
    id: ObjectIdentity,
    k: &'static Kernels,
    index_first: u32,
    on_held: &mut dyn FnMut(u64),
) -> Result<(u32, u8)> {
    /// The level being built's refs, and their keys' bytes.
    struct Up {
        refs: Vec<GroupRef>,
        key_bytes: usize,
    }
    impl Up {
        fn extend(&mut self, refs: impl Iterator<Item = GroupRef>) {
            for r in refs {
                self.key_bytes += r.last_key.capacity();
                self.refs.push(r);
            }
        }
        fn bytes(&self) -> u64 {
            (self.refs.capacity() * size_of::<GroupRef>() + self.key_bytes) as u64
        }
    }
    let mut next = index_first;
    let mut up = Up {
        refs: Vec::new(),
        key_bytes: 0,
    };
    let mut ib = GroupBuilder::for_index(config, id, k, 0, next)?;
    for i in 0..level0.len() {
        let (seq, page) = (level0.seqs[i], level0.pages[i]);
        ib.add_index(
            level0.key(i),
            seq,
            &[level0.runs[i], level0.fronts[i]],
            page,
        )?;
        if ib.closed_pages() >= DRAIN_PAGES {
            ib.drain_closed(&mut |p| sink.append_pages(p))?;
        }
        up.extend(ib.drain_refs());
        on_held(ib.buffered_bytes() + up.bytes());
    }
    let mut levels: u8 = 1;
    loop {
        let r = ib.finish()?;
        sink.append_pages(&r.pages)?;
        up.extend(r.refs.into_iter());
        let n = u32::try_from(up.refs.len()).map_err(|_| invalid("the index passes 2^32 pages"))?;
        next = next
            .checked_add(n)
            .ok_or_else(|| invalid("the index passes 2^32 pages"))?;
        if up.refs.len() == 1 {
            return Ok((next - index_first, levels));
        }
        // The level below's refs, held while the next level is built over
        // them.
        let entries = std::mem::take(&mut up.refs);
        let below =
            (entries.capacity() * size_of::<GroupRef>() + std::mem::take(&mut up.key_bytes)) as u64;
        ib = GroupBuilder::for_index(config, id, k, levels, next)?;
        levels = levels
            .checked_add(1)
            .ok_or_else(|| invalid("the index passes 255 levels"))?;
        for e in &entries {
            ib.add_index(&e.last_key, e.last_seq, &[], e.page)?;
            if ib.closed_pages() >= DRAIN_PAGES {
                ib.drain_closed(&mut |p| sink.append_pages(p))?;
            }
            up.extend(ib.drain_refs());
            on_held(below + ib.buffered_bytes() + up.bytes());
        }
    }
}

// ───────────────────────────── reading ─────────────────────────────

/// A key page named by the fence (index level 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupLoc {
    /// Key page ordinal, `0..key_pages`.
    pub ordinal: u32,
    /// Its logical page.
    pub page: u32,
    /// Index level 0's `run` and `front` for it.
    pub run: u8,
    pub front: u8,
}

/// Where [`Table2::get`] found the visible version of a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found {
    pub group: GroupLoc,
    /// The entry's index in its key page.
    pub index: u16,
    pub seq: Seq,
    pub kind: ValueKind,
    /// `Inline`: bytes of the key page; `Run`: bytes of the group's run;
    /// `Large`: the extent; `None`: a tombstone.
    pub value: ValueLoc,
    /// Slice CD (C8): a packed value's dictionary slot, its key page's
    /// trailer `dict` (design 06 §3.1, at most 8 on a page that parsed;
    /// 255 stands for any larger one); 0 for any other kind. A `u8`, so
    /// `Found` stays 48 bytes.
    pub dict: u8,
}

/// Slice CD (C8, C10): whether `k` is a packed kind (2 or 5), by one
/// shift of a constant: no compare chain on a codec-0 read's path.
#[inline(always)]
pub(crate) fn is_packed(k: ValueKind) -> bool {
    const PACKED: u8 = (1 << ValueKind::PackedValue as u8) | (1 << ValueKind::PackedRun as u8);
    (PACKED >> (k as u8 & 7)) & 1 == 1
}

/// Slice CD fix round (review finding 2, design 06 §5.2): a point read's
/// decode hook. A read given one decodes a packed value (kinds 2 and 5)
/// straight from where its stored bytes lie: an inline value, and a run
/// value inside one page, from the page's frame; a run value that crosses
/// pages from the hook's [`Unpack::gather`] scratch, which its pieces are
/// copied into. Raw kinds never reach it.
pub(crate) trait Unpack {
    /// Decodes `stored`, a packed value of dictionary slot `slot`, into
    /// `out` (empty): exactly the value on success.
    fn unpack(&mut self, slot: u16, stored: &[u8], out: &mut Vec<u8>) -> Result<()>;
    /// The reusable scratch a stored value that crosses pages is gathered
    /// into, empty.
    fn gather(&mut self) -> &mut Vec<u8>;
    /// Decodes the gathered bytes (a packed value of slot `slot`) into
    /// `out` (empty).
    fn unpack_gathered(&mut self, slot: u16, out: &mut Vec<u8>) -> Result<()>;
    /// Slice OPT1 (design 06 §I.6 `Db::stats`): the store's read counters
    /// a cold get on an ILV table counts into; `None` (the default) counts
    /// nothing.
    fn read_stats(&self) -> Option<&ReadCounters> {
        None
    }
}

/// Slice OPT1 (speed item 5): a found run value whose bytes lie in one run
/// page `page` (held in `held`): a packed one with a hook is decoded from
/// the page into `out`, with no gather scratch; otherwise `None` (the
/// caller copies or gathers as before).
#[inline]
fn unpack_single(
    f: &Found,
    s: &RunSpan,
    held: &[Option<Arc<CachedPage>>],
    out: &mut Vec<u8>,
    up: &mut Option<&mut (dyn Unpack + '_)>,
) -> Option<Result<()>> {
    if s.j0 != s.j1 || !is_packed(f.kind) {
        return None;
    }
    let up = up.as_mut()?;
    let page = held.get(s.j0 as usize).and_then(Option::as_deref);
    Some(
        s.bytes_in(s.j0, page)
            .and_then(|b| up.unpack(u16::from(f.dict), b, out)),
    )
}

/// Slice CD fix round: a found value's bytes into `out` by `fill`, or, for
/// a packed value with a hook, gathered by `fill` into the hook's scratch
/// and decoded from there into `out`.
#[inline]
fn fill_value(
    f: &Found,
    out: &mut Vec<u8>,
    up: Option<&mut (dyn Unpack + '_)>,
    fill: impl FnOnce(&mut Vec<u8>) -> Result<()>,
) -> Result<()> {
    match up {
        Some(up) if is_packed(f.kind) => {
            fill(up.gather())?;
            up.unpack_gathered(u16::from(f.dict), out)
        }
        _ => fill(out),
    }
}

// Slice CD: the slot did not grow a point read's result (48 bytes before).
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Found>() == 48);

/// A multiplicative hasher for `(logical page, class)` keys: the cache
/// stand-in's keys are page numbers the table chose, so a fast hash is
/// safe.
#[derive(Debug, Default, Clone, Copy)]
struct PageHasher(u64);

const PAGE_HASH_K: u64 = 0x9E37_79B9_7F4A_7C15;

impl Hasher for PageHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(PAGE_HASH_K);
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(n)).wrapping_mul(PAGE_HASH_K);
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(n)).wrapping_mul(PAGE_HASH_K);
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(PAGE_HASH_K);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The class of a cached page (decision "G3 scope": the cache unit is one
/// 4 KiB page keyed by table, logical page and class).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageClass {
    /// A key page: cached with the layout its verification derived.
    Key,
    /// A run page, verified against its key page's `rhash`.
    Run,
}

impl PageClass {
    /// The class's code in a cache key (`page << 2 | code`).
    #[inline]
    pub(crate) fn code(self) -> u64 {
        match self {
            PageClass::Key => 0,
            PageClass::Run => 1,
        }
    }
}

/// Slice 050 (E): the class of a metadata page a table held as a shell
/// reads through the cache (design 04 §2.3's typed lookups). Kept apart
/// from [`PageClass`], whose two classes callers match on: only the
/// engine's cache views hold metadata pages
/// ([`Table2Cache::get_meta`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaClass {
    /// An index page, cached with the layout its verification derived.
    Index,
    /// A filter page (`GF2`), cached with no layout.
    Filter,
}

impl MetaClass {
    /// The class's code in a cache key (`page << 2 | code`), apart from
    /// [`PageClass::code`]'s.
    #[inline]
    pub(crate) fn code(self) -> u64 {
        match self {
            MetaClass::Index => 2,
            MetaClass::Filter => 3,
        }
    }
}

/// A verified page as a [`Table2Cache`] holds it: its bytes, in a 4 KiB
/// frame of their own, and, for a key page, the layout its verification
/// derived, so a hit reads no header and derives nothing. Only a table
/// reader makes one, after verifying the page.
///
/// Slice 045: a single-page miss reads straight into the frame it admits,
/// verifies it there, and admits that frame; frames the cache evicts, or
/// did not keep, go back to the reading thread as spares
/// ([`crate::pipeline::SPARE_PAGES`]) when no one else holds them. The
/// handle is the layout (40 bytes, its `Option` niche-packed) and the
/// frame's 8-byte pointer: `PAGE_CHARGE` is the frame, the handle and the
/// `Arc`'s two counts.
///
/// The frame (slice 045: one page, aligned to 4 KiB, so that the uncached
/// `StdFs` reads a page straight into it: one OS read, no bounce buffer, no
/// copy) is a [`PageFrame`]: since slice 054 a frame of the cache's wired
/// frame arena ([`FrameArena`]), or a boxed frame of its own (no arena, or
/// the arena's fallback). A clone's frame is boxed.
#[derive(Clone)]
pub struct CachedPage {
    meta: Option<ViewMeta>,
    frame: PageFrame,
}

impl CachedPage {
    /// A new, zeroed, boxed frame with no layout: two allocations, the
    /// `Arc` and the frame, of `PAGE_CHARGE` bytes together.
    #[inline(never)]
    pub(crate) fn blank() -> Arc<CachedPage> {
        CachedPage::in_frame(PageFrame::zeroed())
    }

    /// `frame`, its bytes as they are, with no layout (slice 054).
    #[inline]
    pub(crate) fn in_frame(frame: PageFrame) -> Arc<CachedPage> {
        Arc::new(CachedPage { meta: None, frame })
    }

    /// The page's frame (slice 054: whose arena it came from).
    #[inline]
    pub(crate) fn frame(&self) -> &PageFrame {
        &self.frame
    }

    /// A page of `bytes` with `meta`, copied once into a frame: a spare
    /// frame of this thread's, else a new one (slice 045: a multi-page
    /// read's admitted pages, and a scan's), through the cache's `arena`
    /// (slice 054, [`take_frame`]).
    #[inline]
    fn copied(
        meta: Option<ViewMeta>,
        bytes: &PageBuf,
        arena: Option<&FrameArena>,
    ) -> Arc<CachedPage> {
        let (mut p, _) = take_frame(arena);
        // A spare or a new frame is unique, so this never clones.
        let m = Arc::make_mut(&mut p);
        m.meta = meta;
        m.frame.copy_from_slice(bytes);
        count_copy();
        p
    }

    /// A page of `bytes` with `meta`, copied into a frame (a spare of this
    /// thread's, else a new one) without counting a copy: slice 050's tail
    /// and demotion, which copy a shell's root once, at load.
    fn filled(meta: Option<ViewMeta>, bytes: &PageBuf) -> Arc<CachedPage> {
        let (mut p, _) = take_frame(None);
        let m = Arc::make_mut(&mut p);
        m.meta = meta;
        m.frame.copy_from_slice(bytes);
        p
    }

    /// Clears the layout (a frame about to be read into).
    #[inline]
    pub(crate) fn clear_meta(&mut self) {
        self.meta = None;
    }

    /// The frame's bytes, to read into.
    #[inline]
    pub(crate) fn frame_mut(&mut self) -> &mut PageBuf {
        &mut self.frame
    }

    /// The page's 4,096 bytes.
    #[inline]
    pub fn bytes(&self) -> &PageBuf {
        &self.frame
    }

    /// The page's class.
    pub fn class(&self) -> PageClass {
        if self.meta.is_some() {
            PageClass::Key
        } else {
            PageClass::Run
        }
    }

    /// A key page with its layout, read in place.
    fn view(&self, kernels: &'static Kernels) -> Option<KeyPageView<'_>> {
        self.meta
            .map(|m| KeyPageView::attach(self.bytes(), kernels, m))
    }
}

impl std::fmt::Debug for CachedPage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedPage")
            .field("class", &self.class())
            .finish_non_exhaustive()
    }
}

/// The page cache a table v2 reads through: verified pages, shared as
/// `Arc`s (the shape of the engine's `BlockCache`, whose `get` returns a
/// handle). Keyed by object, logical page and class. The table verifies a
/// page before it inserts it, and trusts what `get` returns: an
/// implementation must return only pages the table inserted for that key.
/// It may evict at any time; the table then reads and verifies again.
pub trait Table2Cache {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>>;
    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>);

    /// Slice 054: the frame arena the cache's pages are read or copied
    /// into ([`FrameArena`]); `None` (the default): boxed frames, as before.
    #[inline]
    fn frames(&self) -> Option<&FrameArena> {
        None
    }

    /// [`Table2Cache::get`] by a reader that will next touch the page's
    /// bytes `[from, from + len)`: a cache that can may start fetching them
    /// before the handle arrives (slice 045, the engine's page cache). A
    /// hint only; the default is `get`.
    #[inline]
    fn get_at(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        from: usize,
        len: usize,
    ) -> Option<Arc<CachedPage>> {
        let _ = (from, len);
        self.get(object_id, page, class)
    }

    /// [`Table2Cache::insert`], admitted as `priority` (slice 043, design
    /// 04 §2.4): the table calls this, never `insert`. A key page with
    /// runs a point read loaded is `Protected` (a key page with no run
    /// `Normal`), a key page a scan read `Normal` (slice 062), a run page a
    /// point read needed `Normal`, a run page a scan read `Low`. The
    /// default ignores the priority.
    fn insert_with(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) {
        let _ = priority;
        self.insert(object_id, page, class, value);
    }

    /// [`Table2Cache::insert_with`], returning a page the insert evicted
    /// (or did not keep), if any, so the reading thread can reuse its frame
    /// when no one else holds it (slice 045). The table calls this; the
    /// default inserts with `insert_with` and returns nothing.
    #[inline]
    fn insert_recycling(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        self.insert_with(object_id, page, class, value, priority);
        None
    }

    /// Slice 050 (E): metadata page `page` of class `class` of a table held
    /// as a shell, if the cache holds it. The default holds none (a cache
    /// that is not the engine's: every shell read misses).
    #[inline]
    fn get_meta(&mut self, object_id: u64, page: u32, class: MetaClass) -> Option<Arc<CachedPage>> {
        let _ = (object_id, page, class);
        None
    }

    /// Slice 050 (E): admits a shell's metadata page as `priority`,
    /// returning a page the insert evicted or did not keep, as
    /// [`Table2Cache::insert_recycling`]. The default keeps nothing and
    /// hands `value` back.
    #[inline]
    fn insert_meta(
        &mut self,
        object_id: u64,
        page: u32,
        class: MetaClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        let _ = (object_id, page, class, priority);
        Some(value)
    }
}

/// Admits `value` to `cache` as `insert_recycling` does, and keeps the
/// page it hands back as a spare frame when no one else holds it.
#[inline]
fn admit<C: Table2Cache + ?Sized>(
    cache: &mut C,
    object_id: u64,
    page: u32,
    class: PageClass,
    value: Arc<CachedPage>,
    priority: Priority,
) {
    if let Some(old) = cache.insert_recycling(object_id, page, class, value, priority) {
        recycle_into(old, cache.frames());
    }
}

/// How a key page a point read loads is admitted (slice 043, design 04
/// §2.4): `Protected` when its group has run pages (§2.3's `Key` class),
/// `Normal` when it has none (the `Data` class). `run` is level 0's `run`,
/// which a verified key page's `run_pages` equals. This is the point-read
/// rule only: a scan admits its key pages `Normal` (slice 062,
/// [`Table2Iter`]'s fill).
#[inline]
fn key_priority(g: &GroupLoc) -> Priority {
    if g.run > 0 {
        Priority::Protected
    } else {
        Priority::Normal
    }
}

/// An unbounded [`Table2Cache`]: a stand-in for the engine's page cache in
/// tests and benchmarks.
#[derive(Debug, Default)]
pub struct PageCache {
    pages: HashMap<(u64, u64), Arc<CachedPage>, BuildHasherDefault<PageHasher>>,
}

#[inline]
fn cache_key(object_id: u64, page: u32, class: PageClass) -> (u64, u64) {
    (object_id, u64::from(page) << 2 | class.code())
}

impl PageCache {
    pub fn new() -> PageCache {
        PageCache::default()
    }

    /// Pages held.
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn clear(&mut self) {
        self.pages.clear();
    }
}

impl Table2Cache for PageCache {
    #[inline]
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages.get(&cache_key(object_id, page, class)).cloned()
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.pages.insert(cache_key(object_id, page, class), value);
    }
}

/// Page verifications run on this thread so far: every page checksum (K1)
/// and every K4 validation the table v2 reader and `KeyPageView` run (one
/// count per page verified). A cache hit adds nothing (slice 038,
/// acceptance 5).
pub fn page_checks() -> u64 {
    crate::page::checks()
}

/// IL6 test hook (design 06 §I.3.2, the check counter): value-page
/// hashes run on this thread so far, one per 4,096-byte page of an ILV
/// table hashed against a key page's `rhash[j]` (L2 a), on every read path
/// (gets, user scans, compaction inputs). A page taken from the cache (L2
/// b) or lent under the scan memo (L2 c) adds nothing. IL9: `Db::verify`
/// counts each value page it hashes here too, on the calling thread (one
/// per value page of an ILV table, §I.5.1 item 3).
#[doc(hidden)]
pub fn ilv_value_hashes() -> u64 {
    ILV_VALUE_HASHES.with(std::cell::Cell::get)
}

/// IL6 test hook (design 06 §I.3.2): carried pages read apart on this
/// thread so far: a scan span that started without its first group's
/// carried page (level 0's walk could not see it, a shell's index-page
/// boundary), so the page was read on its own, one page.
#[doc(hidden)]
pub fn ilv_carried_reads_apart() -> u64 {
    ILV_CARRIED_APART.with(std::cell::Cell::get)
}

thread_local! {
    /// [`ilv_value_hashes`] of this thread.
    static ILV_VALUE_HASHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// [`ilv_carried_reads_apart`] of this thread.
    static ILV_CARRIED_APART: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one carried page read apart on this thread.
#[inline]
fn count_carried_apart() {
    ILV_CARRIED_APART.with(|c| c.set(c.get() + 1));
}

/// Slice OPT1 (design 06 §I.6; ruling 1 moved these from `Db::stats` to
/// the verify report): one table's entries by what they hold, counted by
/// [`verify_table`]'s key-page walk over the key pages that verified.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EntryCounts {
    /// Kinds 0 and 2: the value in its key page.
    pub inline_values: u64,
    /// Kinds 3, 4 and 5: a run, the value stream, the large region.
    pub out_of_line_values: u64,
    /// Raw `Value` entries (kinds 0 and 4) of a table with codec 1 above
    /// the open options' `min_value_bytes` and at most `MAX_RAW_LEN`
    /// bytes: candidates the writer stored raw (a table records no
    /// candidate floor).
    pub raw_fallback_values: u64,
    /// The packed values' (kinds 2 and 5) stored bytes.
    pub packed_stored_bytes: u64,
}

impl EntryCounts {
    /// Counts key page `v`'s entries; `codec` is the table's (a non-zero
    /// `codec_mask`).
    fn add_page(&mut self, v: &KeyPageView<'_>, codec: bool, min_value_bytes: usize) {
        for i in 0..v.len() {
            let kind = v.kind_at(i);
            let len = match v.value(i) {
                ValueLoc::Inline { start, end } => end.saturating_sub(start),
                ValueLoc::Run { start, end } => end.saturating_sub(start) as usize,
                ValueLoc::Large(_) | ValueLoc::None => 0,
            };
            let candidate = codec && len > min_value_bytes && len <= crate::compress::MAX_RAW_LEN;
            match kind {
                ValueKind::Tombstone => {}
                ValueKind::Inline => {
                    self.inline_values += 1;
                    self.raw_fallback_values += u64::from(candidate);
                }
                ValueKind::Run => {
                    self.out_of_line_values += 1;
                    self.raw_fallback_values += u64::from(candidate);
                }
                ValueKind::Large => self.out_of_line_values += 1,
                ValueKind::PackedValue => {
                    self.inline_values += 1;
                    self.packed_stored_bytes += len as u64;
                }
                ValueKind::PackedRun => {
                    self.out_of_line_values += 1;
                    self.packed_stored_bytes += len as u64;
                }
            }
        }
    }
}

// ───────────────────────────── OPT1: the store's read counters ─────────────────────────────

/// Counts `n` scan events `c` into a scan's store counters, unless the
/// scan is a compaction input (`input`).
#[inline]
fn count_scan(stats: Option<&ReadCounters>, input: bool, c: ReadCounter, n: u64) {
    if !input && let Some(s) = stats {
        s.add(c, n);
    }
}

/// Slice OPT1 (design 06 §I.6 "`Db::stats`"): one of a store's read
/// counters ([`ReadCounters`]); `crate::db::ReadStats` names each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum ReadCounter {
    /// A cold get on an ILV table that read its key page alone first.
    ColdKeyPage,
    /// A cold get on an ILV table that read its range in one read by the
    /// get map's record.
    ColdMap,
    /// A cold get on an ILV table that took the fallback (record `0xFF`,
    /// no map, no tag).
    ColdFallback,
    /// Group-region pages those cold gets read.
    GetPages,
    /// Pages a cold get read by the map for a tag that was not its value's.
    TagCollision,
    /// Carried pages a scan read apart.
    CarriedApart,
    /// Covered pages a scan lent under the memo without hashing them.
    MemoReuses,
    /// `fill_ck` loads.
    FillCk,
    /// `fill_ck` loads that read nothing.
    FillCkEmpty,
    /// Holes a scan read on their own (one page each).
    HolesFilled,
    /// Slice OPS-2 (`Options::count_reads`): keys a point get found.
    GetFound,
    /// Slice OPS-2: keys a point get did not find.
    GetMissed,
    /// Slice OPS-2: iterators opened, and scans.
    Iterators,
}

/// The number of [`ReadCounter`]s.
pub(crate) const READ_COUNTERS: usize = 13;

/// Shards of a [`ReadCounters`]: each reader thread writes one of its own
/// (round robin), so no line is shared by readers up to this many.
const READ_SHARDS: usize = 16;

/// One shard of a [`ReadCounters`], on cache lines of its own.
#[repr(align(128))]
#[derive(Debug, Default)]
struct ReadShard([std::sync::atomic::AtomicU64; READ_COUNTERS]);

const _: () = assert!(std::mem::size_of::<ReadShard>() == 128);

/// Slice OPT1 (design 06 §I.6: "the real ones are per-thread or sampled,
/// never shared atomics on the get path"): a store's read counters since
/// its open, one shard per reader thread (relaxed adds on a line only that
/// thread writes), summed by `Db::stats`. Touched only off the hot paths:
/// a cold get on an ILV table, and a scan's ILV page events; slice OPS-2:
/// every get, iterator and scan too, but only with `Options::count_reads`.
///
/// Memory: 2 KiB (16 shards of 128 B), fixed, not charged to the budget.
#[derive(Debug)]
pub(crate) struct ReadCounters {
    shards: Box<[ReadShard]>,
    /// Threads given a shard so far.
    next: std::sync::atomic::AtomicUsize,
}

thread_local! {
    /// This thread's [`ReadCounters`] shard, `usize::MAX` until its first
    /// count.
    static READ_SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

impl Default for ReadCounters {
    fn default() -> Self {
        ReadCounters {
            shards: (0..READ_SHARDS).map(|_| ReadShard::default()).collect(),
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl ReadCounters {
    /// Adds `n` to counter `c` on this thread's shard.
    #[inline]
    pub(crate) fn add(&self, c: ReadCounter, n: u64) {
        if n == 0 {
            return;
        }
        let s = READ_SHARD
            .try_with(|x| {
                let s = x.get();
                if s != usize::MAX {
                    return s;
                }
                let s = self.next.fetch_add(1, AtomicOrdering::Relaxed);
                x.set(s);
                s
            })
            .unwrap_or(0)
            % READ_SHARDS;
        self.shards[s].0[c as usize].fetch_add(n, AtomicOrdering::Relaxed);
    }

    /// Every counter, summed over the shards, indexed by [`ReadCounter`].
    pub(crate) fn totals(&self) -> [u64; READ_COUNTERS] {
        let mut t = [0u64; READ_COUNTERS];
        for sh in self.shards.iter() {
            for (a, c) in t.iter_mut().zip(&sh.0) {
                *a = a.saturating_add(c.load(AtomicOrdering::Relaxed));
            }
        }
        t
    }
}

/// Slice 047 (V): key-page verifications run on this thread, split by
/// kind. Index and run pages are not counted here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyPageChecks {
    /// Full checks: every page rule (`check_until`) and the page's level 0
    /// entry, on a read whose bytes were not recorded as verified.
    pub full: u64,
    /// Identity checks: K1 and the header only, on a read whose computed
    /// checksum equals its trailer and the checksum recorded when the page
    /// last passed a full check.
    pub identity: u64,
}

/// Slice 047 (V): [`KeyPageChecks`] so far on this thread. Both kinds also
/// count in [`page_checks`].
pub fn key_page_checks() -> KeyPageChecks {
    KEY_PAGE_CHECKS.with(std::cell::Cell::get)
}

thread_local! {
    /// [`key_page_checks`] of this thread.
    static KEY_PAGE_CHECKS: std::cell::Cell<KeyPageChecks> =
        const { std::cell::Cell::new(KeyPageChecks { full: 0, identity: 0 }) };
}

/// Counts one key-page check on this thread: a full one, or an identity
/// one.
#[inline]
fn count_key_page_check(full: bool) {
    KEY_PAGE_CHECKS.with(|c| {
        let mut k = c.get();
        if full {
            k.full += 1;
        } else {
            k.identity += 1;
        }
        c.set(k);
    });
}

/// One entry of [`Table2Iter`], borrowed until the next call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryRef<'a> {
    pub key: &'a [u8],
    pub seq: Seq,
    pub kind: ValueKind,
    /// The value's bytes, resolved and verified (empty for a tombstone);
    /// a packed value's stored bytes (kinds 2 and 5).
    pub value: &'a [u8],
    /// Slice CD (C10): a packed value's dictionary slot (its key page's
    /// trailer `dict`); 0 for any other kind.
    pub dict: u16,
}

/// An open table v2.
///
/// Slice 050 (A): in one of two forms. **Full** (`shell` is `None`): the
/// filter and index pages, index level 0 decoded and the fence, as before.
/// **Shell**: the footer, cutoffs and seed, and the root index page,
/// verified once ([`Shell`]); `meta`, `level0` and `fence` are empty, and
/// every read pages the filter and index through the cache (B, C, D). The
/// Full paths are unchanged behind one branch on `shell`.
pub struct Table2 {
    footer: Footer,
    seed: u64,
    cutoffs: Cutoffs,
    file: Arc<dyn ReadableFile>,
    kernels: &'static Kernels,
    /// Pages `[filter_first, footer)`: the filter planes, then the index.
    meta: BlockBuf,
    /// Index level 0, resident: the fence's entries.
    level0: Level0,
    /// The fence over level 0; slice 050: or, on a shell, its [`Shell`].
    fence: Fence,
    /// Slice 049a: the decoded range-tombstone section, in both forms
    /// (charged in [`Table2::resident_bytes`]); `None` when the flag is
    /// clear.
    range_dels: Option<Arc<FragList>>,
    /// IL5 (design 06 §I.3.1, §I.6): the most pages a cold point get on
    /// this table, when it is an ILV table, reads in its one read
    /// (`Options::interleave_get_pages`, `1..=64`; the store sets it as
    /// the table loads, [`Table2::set_ilv_get_pages`]). Changes no byte.
    ilv_get_pages: u8,
}

/// IL5: `Options::interleave_get_pages`' default, which a table opened
/// outside a store reads with.
pub const DEFAULT_ILV_GET_PAGES: u8 = 8;

/// Slice 050: a Full table's fence, or a shell's root (a shell has no
/// level 0 to fence). One field, so the shell costs a Full table nothing:
/// the box takes the place of the fence, with the variant in a niche of the
/// fence's fields (`TABLE_OVERHEAD`, and so a Full table's charge, are as
/// before the slice; checked below).
enum Fence {
    Full(FenceIndex),
    Shell(Box<Shell>),
}

const _: () = assert!(size_of::<Fence>() == size_of::<FenceIndex>());

/// The fence of a shell: empty (no read reaches it; the shell's paths
/// branch off first).
static NO_FENCE: std::sync::LazyLock<FenceIndex> = std::sync::LazyLock::new(FenceIndex::default);

impl Fence {
    #[inline]
    fn index(&self) -> &FenceIndex {
        match self {
            Fence::Full(f) => f,
            Fence::Shell(_) => &NO_FENCE,
        }
    }
}

/// Slice 050 (A): what a table held as a shell keeps besides its footer:
/// the root index page, verified once at load (its frame, with the layout
/// its verification derived), and the table cache's counters of metadata
/// page reads and hits.
pub(crate) struct Shell {
    /// `None` on an entry-free table (slice 049a), which has no index.
    root: Option<Arc<CachedPage>>,
    stats: Arc<MetaPageStats>,
    /// The charge the table would take Full (`TableCharge::wanted`): its
    /// exact Full charge once a region read learned it (a demotion, a load
    /// or a promotion that read the region but did not keep it, review F3),
    /// else F1's estimate.
    wanted: std::sync::atomic::AtomicU64,
    /// F2: a promotion of this shell failed (its region did not read or
    /// verify); it is not tried again, and the shell reads paged.
    promote_failed: std::sync::atomic::AtomicBool,
}

impl Shell {
    /// The charge the table would take Full.
    pub(crate) fn wanted(&self) -> u64 {
        self.wanted.load(AtomicOrdering::Relaxed)
    }

    /// Records the exact Full charge a region read learned (review F3), so
    /// a later promotion is judged by it rather than by the estimate.
    pub(crate) fn set_wanted(&self, bytes: u64) {
        self.wanted.store(bytes, AtomicOrdering::Relaxed);
    }

    /// Whether a promotion of this shell failed.
    pub(crate) fn promote_failed(&self) -> bool {
        self.promote_failed.load(AtomicOrdering::Relaxed)
    }

    /// Records that a promotion of this shell failed.
    pub(crate) fn set_promote_failed(&self) {
        self.promote_failed.store(true, AtomicOrdering::Relaxed);
    }
}

/// Slice 050 (G): a store's counters of the index and filter pages its
/// shells read from a file (a cache miss) and found in the cache. Relaxed
/// atomics, exact.
#[derive(Debug, Default)]
pub(crate) struct MetaPageStats {
    pub(crate) reads: AtomicU64,
    pub(crate) hits: AtomicU64,
}

/// A key page's level 0 entry as a shell's walk holds it (slice 050, B3
/// rule 4): its separator, and whether the key page is the table's first
/// (`CONT_PREV` must be clear) or last (`CONT_NEXT` must be clear). The
/// fix round's R1: the separator's key is read in place, in the level 0
/// page the walk holds (or from the scan's copy), never stitched.
#[derive(Debug, Clone, Copy)]
struct Sep<'a> {
    key: KeyRef<'a>,
    seq: Seq,
    first: bool,
    last: bool,
}

/// The ordinal of a key page a shell's walk reached: a shell has no
/// resident level 0, so its key pages carry no ordinal (no `verified`
/// slot, no fence position).
const SHELL_ORDINAL: u32 = u32::MAX;

impl std::fmt::Debug for Table2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table2")
            .field("footer", &self.footer)
            .field("level", &self.kernels.level())
            .finish_non_exhaustive()
    }
}

/// Bounds a large reference (design 04 §1.8 "Large reference"): `len` in
/// `65,537..=67,108,864` and the extent inside `large_pages`. Returns the
/// extent's page count.
fn large_extent_pages(r: &LargeRef, large_pages: u32) -> Result<u64> {
    let len = r.len as usize;
    if len <= RUN_VALUE_MAX || len > LARGE_VALUE_MAX {
        return Err(corrupt("large len outside 65,537..=67,108,864"));
    }
    let segments = len.div_ceil(SEGMENT_SIZE);
    let pages = (segments.div_ceil(DIR_ENTRIES) + len.div_ceil(PAGE_SIZE)) as u64;
    if u64::from(r.first_page) + pages > u64::from(large_pages) {
        return Err(corrupt("a large extent passes the large region"));
    }
    Ok(pages)
}

/// A cache hit for a `Run` lookup: `Corruption` unless the cache returned
/// a run page (ruling 5: a key page's bytes are never read as run bytes).
#[inline]
fn run_hit(p: Arc<CachedPage>) -> Result<Arc<CachedPage>> {
    if p.class() == PageClass::Run {
        Ok(p)
    } else {
        Err(corrupt("the cache returned a key page for a run page"))
    }
}

/// IL4 (design 06 §I.3, L1, L2 a): whether value page `page` hashes (K1,
/// `SEED_FILE`) to `want`, the `rhash[j]` of a verified key page that
/// covers it. Only then may a byte of it be lent.
#[inline]
fn ilv_page_ok(k: &Kernels, page: &PageBuf, want: u64) -> bool {
    if planted(Canary::IlvLendUnverified) {
        return true;
    }
    ILV_VALUE_HASHES.with(|c| c.set(c.get() + 1));
    k.xxh3_4096(page, crate::coding::SEED_FILE) == want
}

/// IL4 (design 06 §I.2.3, I6 and I7): where an ILV range ended, as a
/// forward walk of a table's key pages saw it: its last covered page, the
/// offset just past its last byte there (`1..=4,096`), and whether the
/// bytes after that offset are zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IlvEnd {
    page: u32,
    off: usize,
    pad_zero: bool,
}

/// IL5 (design 06 §I.3.1): what a point read knows for an ILV key page's
/// cold read: the key's tag (`None`: no tag, as `Table2::read_value`, or
/// no value wanted) and, on a shell, the carried page from the walk back
/// on its held level 0 page (a Full table walks its resident level 0).
#[derive(Debug, Clone, Copy, Default)]
struct IlvGet {
    tag: Option<u8>,
    walk: Option<u32>,
}

/// The most level 0 entries a walk back for a carried page passes
/// (§I.2.5; `ILV_BACK_MAX`).
const ILV_WALK_MAX: usize = ILV_BACK_MAX as usize;

/// IL5/IL6 (design 06 §I.2.5): the carried page of the key page at logical
/// page `at`, entry `i` of a level 0 page whose value heap is `vh`
/// (`[run, front]` per entry): walk back over the entries with no own
/// page, at most 16; the first with own pages ends on the carried page.
/// `None` when the walk reaches the page's start first. Only the read
/// count depends on it, never an answer.
#[inline]
fn shell_walk_carried(vh: &[u8], i: usize, at: u32) -> Option<u32> {
    for k in 1..=ILV_WALK_MAX {
        let e = i.checked_sub(k)?;
        if *vh.get(2 * e)? > 0 {
            return at.checked_sub(k as u32);
        }
    }
    None
}

/// IL5 (design 06 §I.2.3): an out-of-line value `[start, end)` of an ILV
/// key page's range, as bytes `[s, e)` of its covered pages, on covered
/// pages `j0..=j1` (at most [`MAX_VALUE_PAGES`]).
#[derive(Debug, Clone, Copy)]
struct IlvSpan {
    s: u32,
    e: u32,
    j0: u32,
    j1: u32,
}

impl IlvSpan {
    /// `[start, end)` checked against ILV key page `v`'s range.
    fn of(v: &KeyPageView<'_>, start: u32, end: u32) -> Result<IlvSpan> {
        let r = v
            .ilv()
            .ok_or_else(|| corrupt("an out-of-line value on a key page with no ILV range"))?;
        if start >= end || end > v.run_len() {
            return Err(corrupt("a value outside its key page's range"));
        }
        let ps = PAGE_SIZE as u32;
        let (s, e) = (u32::from(r.head) + start, u32::from(r.head) + end);
        let (j0, j1) = (s / ps, (e - 1) / ps);
        if j1 >= r.covered {
            return Err(corrupt("a value past its key page's covered pages"));
        }
        if (j1 - j0) as usize >= MAX_VALUE_PAGES {
            return Err(corrupt("an out-of-line value on more than 17 pages"));
        }
        Ok(IlvSpan { s, e, j0, j1 })
    }

    /// The value's bytes `[lo, hi)` of covered page `j` (in `j0..=j1`).
    fn piece(&self, j: u32) -> (usize, usize) {
        let ps = PAGE_SIZE as u32;
        let at = j * ps;
        (
            self.s.max(at).saturating_sub(at) as usize,
            self.e.min(at + ps).saturating_sub(at) as usize,
        )
    }
}

/// What a key page tells a point walk ([`Table2::visit`]).
#[derive(Debug, Clone, Copy)]
enum Step {
    /// The visible version is on this page.
    Found(Found),
    /// The key's versions may go on at the key page at this logical page
    /// (`CONT_NEXT`).
    Next(u64),
    /// No version visible in this table.
    Absent,
}

/// A run value's bytes `[start, end)` of its group's run, on run pages
/// `j0..=j1` (at most [`MAX_VALUE_PAGES`]).
#[derive(Debug, Clone, Copy)]
struct RunSpan {
    start: u32,
    end: u32,
    j0: u32,
    j1: u32,
}

impl RunSpan {
    /// `[start, end)` checked against key page `v`'s run: not empty, inside
    /// `run_len`, on run pages below `run_pages`, at most 17 of them.
    fn of(v: &KeyPageView<'_>, start: u32, end: u32) -> Result<RunSpan> {
        if start >= end || end > v.run_len() {
            return Err(corrupt("a run range outside the group's run"));
        }
        let ps = PAGE_SIZE as u32;
        let (j0, j1) = (start / ps, (end - 1) / ps);
        if j1 >= v.run_pages() {
            return Err(corrupt("a run range past the group's run"));
        }
        if (j1 - j0) as usize >= MAX_VALUE_PAGES {
            return Err(corrupt("a run value on more than 17 pages"));
        }
        Ok(RunSpan { start, end, j0, j1 })
    }

    /// The value's length in bytes.
    fn len(&self) -> usize {
        (self.end - self.start) as usize
    }

    /// The bytes `[lo, hi)` of run page `j` (in `j0..=j1`) the value takes.
    fn piece(&self, j: u32) -> (usize, usize) {
        let ps = PAGE_SIZE as u32;
        // end ≤ run_len ≤ 262,144: no overflow.
        let at = j * ps;
        (
            self.start.max(at).saturating_sub(at) as usize,
            self.end.min(at + ps).saturating_sub(at) as usize,
        )
    }

    /// Appends the value's bytes in run page `j`, held as `page` (a cached
    /// `Run` page), to `out`.
    fn copy(&self, j: u32, page: Option<&CachedPage>, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(self.bytes_in(j, page)?);
        Ok(())
    }

    /// The value's bytes in run page `j`, held as `page` (a cached `Run`
    /// page).
    fn bytes_in<'p>(&self, j: u32, page: Option<&'p CachedPage>) -> Result<&'p [u8]> {
        let p = page
            .filter(|p| p.class() == PageClass::Run)
            .ok_or_else(|| corrupt("a run page missing, or cached as a key page"))?;
        let (lo, hi) = self.piece(j);
        p.bytes()
            .get(lo..hi)
            .ok_or_else(|| corrupt("a run range past its page"))
    }
}

impl Table2 {
    /// Opens the table at `path`, whose manifest entry gives its page count
    /// and identity, with the process-wide kernels. Exactly two reads: the
    /// footer page, then `[filter_first, footer)`. A file whose length is
    /// not `pages × 4096` is `Corruption` before any read.
    pub fn open(
        fs: &Arc<dyn Fs>,
        path: &Path,
        pages: u32,
        identity: ObjectIdentity,
    ) -> Result<Table2> {
        Self::open_with_kernels(fs, path, pages, identity, gluon_simd::kernels())
    }

    /// As [`Table2::open`], searching with `kernels`.
    pub fn open_with_kernels(
        fs: &Arc<dyn Fs>,
        path: &Path,
        pages: u32,
        identity: ObjectIdentity,
        kernels: &'static Kernels,
    ) -> Result<Table2> {
        Self::open_inner(fs, path, pages, identity, kernels, &mut |_| Ok(()))
    }

    /// As [`Table2::open`], calling `before_meta` with the verified footer
    /// between the two reads, before the filter and index are read: the
    /// owner charges what the footer implies ([`Table2::implied_bytes`])
    /// before the second read allocates it (slice 040 review, L3). An
    /// error from `before_meta` fails the open.
    pub fn open_charged(
        fs: &Arc<dyn Fs>,
        path: &Path,
        pages: u32,
        identity: ObjectIdentity,
        before_meta: &mut dyn FnMut(&Footer) -> Result<()>,
    ) -> Result<Table2> {
        Self::open_inner(
            fs,
            path,
            pages,
            identity,
            gluon_simd::kernels(),
            before_meta,
        )
    }

    /// What the footer `f` of an object of `pages` pages implies the open
    /// table keeps resident, before the second read: the filter and index
    /// pages it reads (`[filter_first, footer)`), and index level 0's
    /// per-entry columns (one entry per key page; its keys, whose lengths
    /// only the index pages give, are not counted). At most
    /// [`Table2::resident_bytes`] once open.
    ///
    /// Slice 049a: a flagged footer adds the columns of its range-tombstone
    /// list, [`FragList::column_bytes`] of its totals (which `parse_footer`
    /// bounded by the section's size); the section's raw pages are among
    /// the pages read.
    ///
    /// IL2 (design 06 §I.2.5): an ILV footer adds level 0's offsets
    /// column, 4 B per key page; its map pages are among the pages read.
    pub fn implied_bytes(f: &Footer, pages: u32) -> u64 {
        let meta = u64::from(pages.saturating_sub(1).saturating_sub(f.filter_first));
        let per_entry =
            (size_of::<usize>() + size_of::<Seq>() + size_of::<u32>() + 2 + size_of::<AtomicU64>())
                as u64;
        let rd = f.rd.as_ref().map_or(0, |rd| {
            FragList::column_bytes(u64::from(rd.fragments), u64::from(rd.seqs), rd.key_bytes)
        });
        // IL2 (§I.2.5): an ILV table's level 0 adds its offsets column; its
        // map pages are among the pages read.
        let per_entry = per_entry + u64::from(f.ilv_map_pages > 0) * size_of::<u32>() as u64;
        meta * PAGE_SIZE as u64 + u64::from(f.key_pages) * per_entry + rd
    }

    fn open_inner(
        fs: &Arc<dyn Fs>,
        path: &Path,
        pages: u32,
        identity: ObjectIdentity,
        kernels: &'static Kernels,
        before_meta: &mut dyn FnMut(&Footer) -> Result<()>,
    ) -> Result<Table2> {
        let k = kernels;
        let file = fs.open(path)?;
        let len = u64::from(pages) * PAGE_SIZE as u64;
        if pages == 0 || file.len() != len {
            return Err(corrupt(format!(
                "the file holds {} bytes, the manifest says {pages} pages",
                file.len()
            )));
        }
        // Read 1: the footer.
        let footer_no = pages - 1;
        let mut fp = [0u8; PAGE_SIZE];
        file.read_exact_at(u64::from(footer_no) * PAGE_SIZE as u64, &mut fp)?;
        let footer = parse_footer_with(&fp, pages, &identity, k)
            .map_err(|e| e.in_file(|| path.to_path_buf()))?;
        let seed = identity.seed();
        let cutoffs = Cutoffs::new(
            usize::from(footer.inline_max),
            usize::from(footer.old_inline_max),
        )
        .map_err(|_| corrupt("footer: (C, O) out of range"))?;
        // Slice 049a: the charge (`implied_bytes`, the list's columns
        // among it) before the second read and the section's decode, which
        // allocate it; the canary decodes first.
        let late = planted(Canary::RdChargeAfterDecode) && footer.rd.is_some();
        if !late {
            before_meta(&footer)?;
        }

        // Read 2: the filter, the range-tombstone section and the index,
        // `[filter_first, footer)`. The footer tiled them inside the file's
        // length.
        let n = footer_no - footer.filter_first;
        let meta = file.read_block(
            u64::from(footer.filter_first) * PAGE_SIZE as u64,
            n as usize * PAGE_SIZE,
            None,
        )?;
        let (mp, rest) = meta.as_chunks::<PAGE_SIZE>();
        if mp.len() != n as usize || !rest.is_empty() {
            return Err(corrupt("short read of the filter and index"));
        }
        let range_dels = section_of_region(&footer, mp, seed, k)?;
        if late {
            before_meta(&footer)?;
        }
        let (level0, fence) =
            index_of_region(&footer, mp, seed, k).map_err(|e| e.in_file(|| path.to_path_buf()))?;
        Ok(Table2 {
            footer,
            seed,
            cutoffs,
            file,
            kernels,
            meta,
            level0,
            fence: Fence::Full(fence),
            range_dels,
            ilv_get_pages: DEFAULT_ILV_GET_PAGES,
        })
    }

    /// IL5: sets the pages a cold point get on this ILV table may read in
    /// its one read (`Options::interleave_get_pages`), clamped to
    /// `1..=64`. The store calls it as the table loads.
    pub(crate) fn set_ilv_get_pages(&mut self, pages: u8) {
        self.ilv_get_pages = pages.clamp(1, 64);
    }

    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// Slice CB (C5, design 06 §3.3, the `Dict` loader): reads the
    /// dictionary of directory slot `slot` (`1..=dict_count`) from the
    /// dictionary region and checks F14: the bytes from its `len` to its
    /// page boundary are zero and XXH3-64(its `len` bytes, `SEED_FILE`)
    /// is its `dict_id`. `Corruption` when F14 fails or the read does;
    /// `InvalidArgument` for slot 0 or a slot past `dict_count`. One read
    /// of the slot's pages; nothing is sized from an unchecked field
    /// (`parse_footer` bounded the directory, F13).
    pub fn load_dict(&self, slot: u16) -> Result<crate::compress::TableDict> {
        let c = &self.footer.codec;
        let Some(d) = usize::from(slot)
            .checked_sub(1)
            .and_then(|i| c.dicts.get(i))
        else {
            return Err(invalid(format!(
                "load_dict: slot {slot} is not in 1..={}",
                c.dicts.len()
            )));
        };
        // F13 bounded `len` by 65,535 and the entry inside the region, F12
        // the region inside the table: at most 16 pages.
        let len = d.len as usize;
        let pages = len.div_ceil(PAGE_SIZE);
        let first = u64::from(c.dict_first) + u64::from(d.first);
        let mut buf = vec![0u8; pages * PAGE_SIZE];
        self.file
            .read_exact_at(first * PAGE_SIZE as u64, &mut buf)?;
        // F14: a zero tail, and the id is the bytes' XXH3-64.
        check_dict_bytes(&buf, d, self.kernels)
            .map_err(|(_, m)| corrupt(format!("dictionary slot {slot}: {m}")))?;
        buf.truncate(len);
        crate::compress::TableDict::new(&buf)
    }

    /// Slice 049a: the table's decoded range-tombstone section, when it has
    /// one (in either form).
    pub fn range_dels(&self) -> Option<&Arc<FragList>> {
        self.range_dels.as_ref()
    }

    /// The context the page parsers take, from the footer.
    #[inline]
    pub fn context(&self) -> TableContext {
        TableContext {
            object_id: self.footer.object_id,
            seed: self.seed,
            cutoffs: self.cutoffs,
            group_pages: self.footer.group_pages,
            large_pages: self.footer.large_pages,
            // IL2 (rule I1): from the footer's `ILV_TABLE`, never from a
            // process setting.
            ilv: self.footer.ilv_map_pages > 0,
            // Slice CB (C5): from the footer's codec fields (F1, F4).
            codec: self.footer.codec.context(),
        }
    }

    /// IL2 (design 06 §I.2.5): key page `ordinal`'s get-map record offset,
    /// relative to the start of the map section, from level 0's offsets
    /// column. `None` on a runs table, on a shell (which holds no map) and
    /// past the last key page.
    pub fn ilv_map_offset(&self, ordinal: u32) -> Option<u32> {
        self.level0.ilv_offsets.get(ordinal as usize).copied()
    }

    /// The index context, from the footer.
    pub fn index_context(&self) -> IndexContext {
        IndexContext {
            object_id: self.footer.object_id,
            seed: self.seed,
            group_pages: self.footer.group_pages,
            index_first: self.footer.index_first,
            index_pages: self.footer.index_pages,
            index_levels: self.footer.index_levels,
        }
    }

    /// The bytes the open table keeps resident, for its owner to charge:
    /// the filter and index pages, index level 0 (by capacity) and the
    /// fence built over it.
    ///
    /// Slice 050: a shell keeps its root page's frame ([`PAGE_CHARGE`](
    /// crate::cache::PAGE_CHARGE)) and its [`Shell`].
    ///
    /// Slice 049a: both forms add the range-tombstone list's exact bytes
    /// ([`FragList::memory_bytes`]); a Full table's region holds the
    /// section's raw pages. An entry-free shell has no root page.
    pub fn resident_bytes(&self) -> u64 {
        let rd = self.range_dels.as_ref().map_or(0, |l| l.memory_bytes());
        if let Some(sh) = self.shell() {
            let root = if planted(Canary::ShellChargeOmitsRoot) || sh.root.is_none() {
                0
            } else {
                crate::cache::PAGE_CHARGE
            };
            return root + size_of::<Shell>() as u64 + rd;
        }
        self.meta.len() as u64
            + self.level0.memory_bytes()
            + self.fence.index().memory_bytes() as u64
            + rd
    }

    /// Slice 050: whether the table is held as a shell.
    #[inline]
    pub fn is_shell(&self) -> bool {
        self.shell().is_some()
    }

    /// Slice 050: the shell's root and counters, when the table is held as
    /// a shell.
    #[inline]
    pub(crate) fn shell(&self) -> Option<&Shell> {
        match &self.fence {
            Fence::Shell(s) => Some(s),
            Fence::Full(_) => None,
        }
    }

    /// Pages `[filter_first, footer)`.
    fn meta_pages(&self) -> &[PageBuf] {
        self.meta.as_chunks::<PAGE_SIZE>().0
    }

    /// The filter: false only if no key with `key_hash` `hash` was added
    /// (every resident plane is probed).
    pub fn may_contain(&self, hash: u64) -> bool {
        let f = &self.footer;
        // Slice 049a: an entry-free table has no filter, and no key.
        if f.entries == 0 {
            return false;
        }
        let planes = u32::from(f.filter_planes);
        let words = 8 / planes as usize;
        let per = FILTER_SLOTS_PER_PLANE * planes;
        let blk = block_of(hash, f.filter_blocks);
        let (q, s) = (blk / per, (blk % per) as usize);
        let m = masks(hash);
        let mp = self.meta_pages();
        for p in 0..planes {
            // `open` checked every page of every plane.
            let Some(page) = mp.get((p * f.filter_pages_per_plane + q) as usize) else {
                return true;
            };
            let at = G_SLOTS_AT + 4 * words * s;
            for w in 0..words {
                if le32(page, at + 4 * w) & m[p as usize * words + w] == 0 {
                    return false;
                }
            }
        }
        true
    }

    /// P0 (design 04 §3.1, slice 044a): prefetches the filter slot
    /// [`Table2::may_contain`] reads for `hash`, one line per plane, if
    /// prefetch is on.
    #[inline]
    pub(crate) fn prefetch_filter(&self, hash: u64) {
        if !prefetch_on() || self.footer.entries == 0 {
            return;
        }
        let f = &self.footer;
        let planes = u32::from(f.filter_planes);
        let words = 8 / planes as usize;
        let per = FILTER_SLOTS_PER_PLANE * planes;
        let blk = block_of(hash, f.filter_blocks);
        let (q, s) = (blk / per, (blk % per) as usize);
        let mp = self.meta_pages();
        for p in 0..planes {
            if let Some(page) = mp.get((p * f.filter_pages_per_plane + q) as usize) {
                prefetch_lines(Point::P0, page, G_SLOTS_AT + 4 * words * s, 4 * words);
            }
        }
    }

    /// Key page `ordinal` (`< key_pages`) from index level 0.
    #[inline]
    pub fn group(&self, ordinal: u32) -> Option<GroupLoc> {
        let i = ordinal as usize;
        let l = &self.level0;
        Some(GroupLoc {
            ordinal,
            page: *l.pages.get(i)?,
            run: *l.runs.get(i)?,
            front: *l.fronts.get(i)?,
        })
    }

    /// The last `(user key, seq)` of key page `ordinal`, from index level 0.
    pub fn group_last(&self, ordinal: u32) -> Option<(&[u8], Seq)> {
        let i = ordinal as usize;
        let seq = *self.level0.seqs.get(i)?;
        Some((self.level0.key(i), seq))
    }

    /// **The fence, for a point read:** the first key page whose last
    /// `(key, seq)` is at or after `(key, snapshot)` in internal order;
    /// `None` past the last.
    pub fn fence_get(&self, key: &[u8], snapshot: Seq) -> Option<GroupLoc> {
        let i = self
            .fence
            .index()
            .search_get(&self.level0, key, snapshot, self.kernels);
        self.group(u32::try_from(i).ok()?)
    }

    /// **The fence, for a seek:** the first key page whose last user key is
    /// `≥ key`; `None` past the last.
    pub fn fence_seek(&self, key: &[u8]) -> Option<GroupLoc> {
        let i = self
            .fence
            .index()
            .search_seek(&self.level0, key, self.kernels);
        self.group(u32::try_from(i).ok()?)
    }

    /// Tree descent (tests until G4): [`crate::page::index::descend`] over
    /// this table's index pages. Equals `fence_get` in page, `run` and
    /// `front`.
    pub fn descend(&self, key: &[u8], snapshot: Seq) -> Result<Option<GroupRef>> {
        let mp = self.meta_pages();
        let first = self.footer.filter_first;
        let mut fetch = |no: u32| -> Result<&PageBuf> {
            no.checked_sub(first)
                .and_then(|r| mp.get(r as usize))
                .ok_or_else(|| corrupt(format!("descent: page {no} is not resident")))
        };
        crate::page::index::descend(
            &self.index_context(),
            &mut fetch,
            key,
            snapshot,
            self.kernels,
        )
    }

    /// Checks key page `g` (verified by the caller) against its level 0
    /// entry: `run` (the header's `run_pages`), `front`, the last entry,
    /// and `CONT_PREV` clear on the first key page, `CONT_NEXT` on the last
    /// (design 04 §1.8 "Group position").
    fn check_against_level0(
        &self,
        v: &KeyPageView<'_>,
        g: &GroupLoc,
        sep: Option<&Sep<'_>>,
    ) -> Result<()> {
        let p = g.page;
        if v.run_pages() != u32::from(g.run) && !planted(Canary::RunFromIndex) {
            return Err(corrupt(format!(
                "key page at {p}: run_pages {} disagrees with index level 0's run {}",
                v.run_pages(),
                g.run
            )));
        }
        if v.front() != g.front {
            return Err(corrupt(format!(
                "key page at {p}: front {} disagrees with index level 0's front {}",
                v.front(),
                g.front
            )));
        }
        // Slice 050: a shell's walk gives the entry it holds (B3 rule 4),
        // compared in place; a Full table's is its resident level 0's.
        let (ok, first, last_page) = match sep {
            Some(s) => {
                let ok = v.len().checked_sub(1).is_some_and(|last| {
                    v.seq_at(last) == s.seq && v.key_ref(last).eq_with(&s.key, self.kernels)
                });
                (ok, s.first, s.last)
            }
            None => match (self.group_last(g.ordinal), v.len().checked_sub(1)) {
                (Some((key, seq)), Some(last)) => (
                    v.entry_is(last, key, seq),
                    g.ordinal == 0,
                    g.ordinal + 1 == self.footer.key_pages,
                ),
                _ => (false, false, false),
            },
        };
        if !ok {
            return Err(corrupt(format!(
                "key page at {p}: its last entry is not index level 0's separator"
            )));
        }
        if first && v.cont_prev() {
            return Err(corrupt(format!("key page at {p}: CONT_PREV on key page 0")));
        }
        if last_page && v.cont_next() {
            return Err(corrupt(format!(
                "key page at {p}: CONT_NEXT on the last key page"
            )));
        }
        Ok(())
    }

    /// Reads key page `g` alone (one 4 KiB read through `sc`, straight into
    /// a cache frame), verifies it in place (K1, K4, its level 0 entry) and
    /// admits that frame (slice 045). A frame that fails is never admitted:
    /// it goes back to the thread as a spare.
    fn load_key_page<C: Table2Cache + ?Sized>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
    ) -> Result<Arc<CachedPage>> {
        let f = self.read_key_frame(g, cache, sc, sep)?;
        admit(
            cache,
            self.footer.object_id,
            g.page,
            PageClass::Key,
            Arc::clone(&f),
            self.point_key_priority(g),
        );
        Ok(f)
    }

    /// Reads key page `g` alone straight into a cache frame and verifies it
    /// there (K1, K4, its level 0 entry): the frame, with its layout, not
    /// yet admitted. A frame that fails goes back to the thread as a spare.
    fn read_key_frame<C: Table2Cache + ?Sized>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
    ) -> Result<Arc<CachedPage>> {
        let mut f = sc.read_frame(&*self.file, g.page, cache.frames())?;
        if planted(Canary::AdmitBeforeVerify) {
            let id = self.footer.object_id;
            cache.insert_with(id, g.page, PageClass::Key, Arc::clone(&f), key_priority(g));
        }
        let meta = match self.verify_key_frame(&f, g, sep) {
            Ok(m) => m,
            Err(e) => {
                recycle(f);
                return Err(e);
            }
        };
        sc.before_admit(&mut f);
        Arc::make_mut(&mut f).meta = Some(meta);
        Ok(f)
    }

    /// Key page `g` in frame `f`, verified (K1, K4, its level 0 entry):
    /// its layout.
    #[inline]
    fn verify_key_frame(
        &self,
        f: &CachedPage,
        g: &GroupLoc,
        sep: Option<&Sep<'_>>,
    ) -> Result<ViewMeta> {
        Ok(self.verify_key_page(f.bytes(), g, sep)?.detach())
    }

    /// Key page `g`, freshly read as `page`, verified: every page rule and
    /// its level 0 entry.
    ///
    /// Slice 047 (V): K1 runs first, always. When the checksum it computes
    /// equals the page's trailer and the checksum recorded when page `g`
    /// last passed the full check, the bytes are those (unless XXH3-64
    /// collides): an identity check, which takes the layout from the
    /// header ([`KeyPageView::trusted`]). Otherwise the full check runs
    /// (with K1's result), and records the checksum once every rule and
    /// the level 0 check passed.
    #[inline]
    fn verify_key_page<'p>(
        &self,
        page: &'p PageBuf,
        g: &GroupLoc,
        sep: Option<&Sep<'_>>,
    ) -> Result<KeyPageView<'p>> {
        let slot = self.level0.verified.get(g.ordinal as usize);
        let recorded = slot.map_or(0, |s| s.load(AtomicOrdering::Relaxed));
        let trailer = page.last_chunk::<8>().map_or(0, |t| u64::from_le_bytes(*t));
        let sum = if planted(Canary::KeyPageK1Zero) {
            // Review 1 (R4)'s test hook: the computed K1 stands as 0.
            Some(0)
        } else {
            page.first_chunk::<{ gluon_simd::page::CHECKSUM_LEN }>()
                .map(|b| self.kernels.xxh3_4088(b, self.footer_seed()))
        };
        // `recorded != 0`: 0 is "not recorded", so a page whose K1 is 0 is
        // never trusted on a fresh table.
        let identity = if planted(Canary::VerifiedTrustsTrailer) {
            recorded != 0 && trailer == recorded
        } else {
            recorded != 0 && sum == Some(trailer) && trailer == recorded
        };
        if identity {
            count_check();
            count_key_page_check(false);
            return Ok(KeyPageView::trusted(page, g.page, self.kernels));
        }
        count_key_page_check(true);
        if let Some(s) = slot
            && sum == Some(trailer)
            && planted(Canary::VerifiedRecordedAtK1)
        {
            s.store(trailer, AtomicOrdering::Relaxed);
        }
        let v = self.full_key_check(page, g, sum, sep)?;
        if let (Some(s), Some(c)) = (slot, sum) {
            s.store(c, AtomicOrdering::Relaxed);
        }
        Ok(v)
    }

    /// The seed of the table's page checksums (K1).
    #[inline]
    fn footer_seed(&self) -> u64 {
        // `context().seed`, without building the context.
        self.seed
    }

    /// Key page `g`'s full check (every page rule and its level 0 entry),
    /// `sum` its K1 checksum when computed.
    #[inline]
    fn full_key_check<'p>(
        &self,
        page: &'p PageBuf,
        g: &GroupLoc,
        sum: Option<u64>,
        sep: Option<&Sep<'_>>,
    ) -> Result<KeyPageView<'p>> {
        let v = KeyPageView::parse_summed(page, g.page, &self.context(), self.kernels, sum)
            .map_err(|e| in_table(e, &*self.file, self.footer.object_id))?;
        self.check_against_level0(&v, g, sep)?;
        Ok(v)
    }

    /// Slice 047 (V): the scan path's verification of key page `g`: always
    /// the full check, which records the page's checksum once it passed.
    fn verify_key_page_full<'p>(
        &self,
        page: &'p PageBuf,
        g: &GroupLoc,
        sep: Option<&Sep<'_>>,
    ) -> Result<KeyPageView<'p>> {
        let sum = page
            .first_chunk::<{ gluon_simd::page::CHECKSUM_LEN }>()
            .map(|b| self.kernels.xxh3_4088(b, self.footer_seed()));
        count_key_page_check(true);
        let v = self.full_key_check(page, g, sum, sep)?;
        if let (Some(s), Some(c)) = (self.level0.verified.get(g.ordinal as usize), sum) {
            s.store(c, AtomicOrdering::Relaxed);
        }
        Ok(v)
    }

    /// The level 0 entry of `ordinal`, or `Corruption`.
    #[inline]
    fn loc(&self, ordinal: u32) -> Result<GroupLoc> {
        self.group(ordinal)
            .ok_or_else(|| corrupt(format!("key page ordinal {ordinal} past key_pages")))
    }

    /// What key page `g` (viewed as `v`) says of `key` at `snapshot`: K2
    /// and K3, then `CONT_NEXT` to `p + 1 + run_pages` when the key's
    /// versions may go on past the page.
    /// `t` is the key's tag when the caller has its hash (slice 045, item
    /// 4), so K3 does not hash the key again.
    #[inline]
    fn step_for(
        &self,
        v: &KeyPageView<'_>,
        g: &GroupLoc,
        key: &[u8],
        t: Option<u8>,
        snapshot: Seq,
    ) -> Step {
        let i = match t {
            Some(t) => v.get_tagged(key, t, snapshot),
            None => v.get(key, snapshot),
        };
        match i {
            Some(i) => {
                let kind = v.kind_at(i);
                Step::Found(Found {
                    group: *g,
                    // At most 255.
                    index: i as u16,
                    seq: v.seq_at(i),
                    kind,
                    value: v.value(i),
                    // Read only for a packed kind: a raw get does not touch
                    // the trailer.
                    dict: if is_packed(kind) {
                        u8::try_from(v.dict()).unwrap_or(u8::MAX)
                    } else {
                        0
                    },
                })
            }
            None => {
                let last = v.len().saturating_sub(1);
                if v.is_empty() || !v.cont_next() || v.cmp_key(last, key) != Ordering::Equal {
                    return Step::Absent;
                }
                let run = if planted(Canary::RunFromIndex) {
                    u64::from(g.run)
                } else {
                    u64::from(v.run_pages())
                };
                Step::Next(u64::from(g.page) + 1 + run)
            }
        }
    }

    /// The point walk (design 04 §3.2 steps 6 to 9 and "Cold path"): the
    /// fence's key page, then each `CONT_NEXT` successor, through
    /// [`Table2::visit`]. With `out`, the found version's value goes there
    /// (`out` empty on entry). `gap` is the reader gap; `None` reads every
    /// key page alone (`Table2::get`, which needs no value). `hash` is
    /// `key_hash(key)` when the caller has it. Slice CD fix round: `up`,
    /// if given, decodes a packed value into `out` ([`Unpack`]).
    #[allow(clippy::too_many_arguments)]
    fn point<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
        mut out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        hash: Option<u64>,
        mut up: Option<&mut (dyn Unpack + '_)>,
    ) -> Result<Option<Found>> {
        // Slice 049a: an entry-free table holds no entry; nothing is read.
        if self.footer.entries == 0 {
            return Ok(None);
        }
        if let Some(sh) = self.shell() {
            return self.shell_point(sh, key, snapshot, cache, out, gap, hash, up);
        }
        let t = hash.map(tag);
        // IL5 (design 06 §I.3.1): a value read on an ILV table looks its
        // key page's get-map record up by the key's tag.
        let ilv = IlvGet {
            tag: (gap.is_some() && self.is_ilv()).then(|| t.unwrap_or_else(|| tag(key_hash(key)))),
            walk: None,
        };
        let n = self.footer.key_pages;
        let mut ord = self
            .fence
            .index()
            .search_get(&self.level0, key, snapshot, self.kernels) as u64;
        let mut expect: Option<u64> = None;
        let mut sc = ReadScratch::new();
        while ord < u64::from(n) {
            let g = self.loc(ord as u32)?;
            if expect.is_some_and(|e| e != u64::from(g.page)) {
                return Err(corrupt(format!(
                    "key page at {}: not at p + 1 + run_pages of the page before",
                    g.page
                )));
            }
            let step = self.visit(
                &g,
                cache,
                out.as_deref_mut(),
                gap,
                &mut sc,
                None,
                ilv,
                up.as_deref_mut(),
                |v| Ok(self.step_for(v, &g, key, t, snapshot)),
            )?;
            match step {
                Step::Found(f) => return Ok(Some(f)),
                Step::Absent => return Ok(None),
                Step::Next(p) => expect = Some(p),
            }
            ord += 1;
        }
        Ok(None)
    }

    /// Key page `g` and what `resolve` makes of it; on [`Step::Found`] with
    /// `out`, the value into `out`.
    ///
    /// - **Hit:** P2 (the page's front burst), `resolve`, the value
    ///   ([`Table2::value_into`]).
    /// - **Miss, `gap` given and the group's run `1..=min(g + 1, 63)`
    ///   pages:** [`Table2::visit_group`], one read of the group.
    /// - **Any other miss:** the key page alone, verified and admitted,
    ///   then `resolve` and the value as on a hit.
    ///
    /// IL5 (design 06 §I.3.1): on an ILV table a value read's miss reads
    /// as the key page's get-map record says ([`Table2::ilv_get_range`]):
    /// one read of the key page and the pages the key's value needs
    /// ([`Table2::visit_ilv`]), or the key page alone.
    #[allow(clippy::too_many_arguments)]
    fn visit<C, R>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
        ilv: IlvGet,
        up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let id = self.footer.object_id;
        let burst = (64 * usize::from(g.front)).min(burst_cap());
        // IL5 (§I.3.1 step 1): the key page's get-map record, hinted before
        // the cache lookup, so a miss finds it near.
        if ilv.tag.is_some()
            && prefetch_on()
            && let Some(b) = self.ilv_record(g.ordinal)
        {
            gluon_simd::prefetch_read(b.as_ptr());
        }
        // The front burst is hinted from the cache entry as the page is
        // found, then again (P2) from the handle (slice 045).
        let (page, read) = match cache.get_at(id, g.page, PageClass::Key, 0, burst) {
            Some(p) => {
                if prefetch_on() {
                    prefetch_lines(Point::P2, p.bytes(), 0, burst);
                }
                (p, false)
            }
            None => {
                // Slice OPT1 (§I.6 `Db::stats`): a cold get on an ILV table
                // of a store is counted.
                if self.is_ilv() && up.as_deref().is_some_and(|u| u.read_stats().is_some()) {
                    return self.visit_ilv_cold(g, cache, out, gap, sc, sep, ilv, up, resolve);
                }
                if let Some(gap) = gap {
                    if self.is_ilv() {
                        // IL5 (§I.3.1 step 3): the read the record says.
                        if let Some((start, end)) = self.ilv_get_range(g, ilv) {
                            return self
                                .visit_ilv(g, start, end, cache, out, gap, sc, sep, up, resolve);
                        }
                    } else if g.run > 0 && whole_group(g.run, gap) {
                        // Runs of up to 4 pages (the default gap's 2) hold 4.
                        return if g.run <= 4 {
                            self.visit_group::<C, R, 4>(g, cache, out, gap, sc, sep, up, resolve)
                        } else {
                            self.visit_group::<C, R, MAX_RUN_PAGES>(
                                g, cache, out, gap, sc, sep, up, resolve,
                            )
                        };
                    }
                }
                (self.load_key_page(g, cache, sc, sep)?, true)
            }
        };
        self.visit_page(page, read, cache, out, gap, sc, up, resolve)
    }

    /// [`Table2::visit`] once key page `page` is held (`read`: this op read
    /// it): `resolve`, then on [`Step::Found`] with `out` the value.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn visit_page<C, R>(
        &self,
        page: Arc<CachedPage>,
        read: bool,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        sc: &mut ReadScratch,
        up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let step = {
            let v = page
                .view(self.kernels)
                .ok_or_else(|| corrupt("a run page cached as a key page"))?;
            let step = resolve(&v)?;
            if let (Step::Found(f), Some(out)) = (&step, out) {
                let gap = gap.unwrap_or(DEFAULT_READ_GAP_PAGES);
                self.value_into(f, &v, cache, out, gap, sc, up)?;
            }
            step
        };
        // A page this op read that the cache did not keep (a bypass, or the
        // cache off) becomes a spare (slice 045).
        if read {
            recycle(page);
        }
        Ok(step)
    }

    /// Slice OPT1 (design 06 §I.6 `Db::stats`): [`Table2::visit`]'s miss
    /// of ILV key page `g` with the store's read counters (`up`'s): the
    /// same reads, then the cold get counted by its kind (key page alone,
    /// one read by the map, the fallback: [`Table2::ilv_cold_kind`]), the
    /// group-region pages it read (the read scratch's count), and, for a
    /// read by the map whose key's value was not out of line (another
    /// key's pair carried its tag), the read's pages besides the key page
    /// as tag-collision pages. A get that fails counts nothing.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn visit_ilv_cold<C, R>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
        ilv: IlvGet,
        mut up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let pages0 = sc.pages_read();
        let range = gap.and_then(|_| self.ilv_get_range(g, ilv));
        let kind = self.ilv_cold_kind(g, ilv, range.is_some());
        let step = match (gap, range) {
            (Some(gap), Some((start, end))) => self.visit_ilv(
                g,
                start,
                end,
                cache,
                out,
                gap,
                sc,
                sep,
                up.as_deref_mut(),
                resolve,
            )?,
            _ => {
                let page = self.load_key_page(g, cache, sc, sep)?;
                self.visit_page(page, true, cache, out, gap, sc, up.as_deref_mut(), resolve)?
            }
        };
        if let Some(st) = up.as_deref().and_then(|u| u.read_stats()) {
            st.add(kind, 1);
            st.add(
                ReadCounter::GetPages,
                sc.pages_read().saturating_sub(pages0),
            );
            if let Some((start, end)) = range {
                let own = matches!(
                    &step,
                    Step::Found(f) if matches!(f.value, ValueLoc::Run { .. })
                );
                if !own {
                    st.add(
                        ReadCounter::TagCollision,
                        u64::from(end.saturating_sub(start).saturating_sub(1)),
                    );
                }
            }
        }
        Ok(step)
    }

    /// Slice OPT1 (§I.6): the kind a cold get of ILV key page `g` is
    /// counted under: the fallback when there is no record to read (a
    /// shell, no tag) or the record is `0xFF`; else one read by the map
    /// when the record gave a range (`ranged`), else the key page alone
    /// (record `0x00`, no pair with the tag, or a range past
    /// `interleave_get_pages`).
    fn ilv_cold_kind(&self, g: &GroupLoc, ilv: IlvGet, ranged: bool) -> ReadCounter {
        let rec = ilv
            .tag
            .and_then(|_| self.ilv_record(g.ordinal))
            .and_then(|r| r.first().copied());
        match rec {
            None | Some(ILV_REC_UNLISTED) => ReadCounter::ColdFallback,
            Some(_) if ranged => ReadCounter::ColdMap,
            Some(_) => ReadCounter::ColdKeyPage,
        }
    }

    /// The whole-group miss (design 04 §3.2 "Cold path"; slice 044, rulings
    /// 2 and 12) of key page `g`, whose run is `1..=min(gap + 1, 63)`
    /// pages:
    ///
    /// 1. The group's run pages are looked up as `Run` from the last one
    ///    down, until one is not cached (at most 63 lookups; usually one).
    /// 2. One read moves the key page and its run up to that page, the
    ///    last run page not cached (no read passes 64 pages). The pages
    ///    below it are looked up only if the value needs them (after the
    ///    key page resolves), so an inline `get` looks up one run page.
    /// 3. The key page is verified (K1, K4, its level 0 entry) and
    ///    `resolve`d. With `out` and a found run value, each page of the
    ///    value that the read moved and the cache did not hold is verified
    ///    against `rhash`: the needed pages. Each page is verified once.
    /// 4. Only then are the key page (`Protected`) and the needed pages
    ///    (`Normal`) admitted: an error admits nothing from the read.
    /// 5. The value is copied from the needed pages and the cached ones
    ///    (whose bytes in the read are dropped unchecked).
    ///
    /// Every other page of the read is read-through: not verified, not
    /// admitted, not copied out of the read buffer (design 04 §2.4).
    #[allow(clippy::too_many_arguments)]
    fn visit_group<C, R, const N: usize>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: u8,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
        up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let id = self.footer.object_id;
        let p = g.page;
        let run = u32::from(g.run);
        // Held run pages, by run page: `N` is the run rounded up to a size
        // class (`visit`), so a short run does not set up and drop 64.
        if run as usize > N {
            return Err(corrupt("a whole-group read past its held pages"));
        }
        let mut held: [Option<Arc<CachedPage>>; N] = [const { None }; N];
        // The read moves run pages `0..last`: up to the last one not
        // cached. Pages from `last - 1` up are looked up (held when cached);
        // those below are looked up only if the value needs them.
        let mut last = 0u32;
        for j in (0..run).rev() {
            let Some(slot) = held.get_mut(j as usize) else {
                return Err(corrupt("a whole-group read past 64 pages"));
            };
            *slot = cache.get(id, p + 1 + j, PageClass::Run);
            if slot.is_none() {
                last = j + 1;
                break;
            }
        }
        if last == 0 {
            // Every run page cached: the read is the key page alone.
            return self.visit_key_alone(g, cache, out, gap, sc, sep, up, resolve, &held);
        }
        let looked_up = last.saturating_sub(1);
        let pages = sc.read(&*self.file, p, 1 + last as usize)?;
        let kp = pages.first().ok_or_else(|| corrupt("a short group read"))?;
        let v = self.verify_key_page(kp, g, sep)?;
        let step = resolve(&v)?;
        // The value's run pages, and those of them the read moved and the
        // cache did not hold (bit j: run page j).
        let mut value: Option<RunSpan> = None;
        let mut need = 0u64;
        if out.is_some()
            && let Step::Found(f) = &step
            && let ValueLoc::Run { start, end } = f.value
        {
            let s = RunSpan::of(&v, start, end)?;
            if s.j1 >= run {
                return Err(corrupt("a run range past the group's run"));
            }
            for j in s.j0..=s.j1 {
                let slot = &mut held[j as usize];
                if j < looked_up {
                    *slot = cache.get(id, p + 1 + j, PageClass::Run);
                }
                if slot.is_none() {
                    need |= 1 << j;
                }
            }
            value = Some(s);
        }
        let verify_through = planted(Canary::VerifyReadThrough);
        for j in 0..last {
            let needed = need >> j & 1 == 1;
            if needed || (verify_through && held[j as usize].is_none()) {
                let rp = pages
                    .get(1 + j as usize)
                    .ok_or_else(|| corrupt("a short group read"))?;
                v.verify_run_page(j, rp)?;
                count_check();
            }
        }
        // Everything the operation needs from the read verified: admit,
        // each admitted page copied once into a frame of its own (slice
        // 045); read-through pages stay in the scratch.
        let key = CachedPage::copied(Some(v.detach()), kp, cache.frames());
        admit(
            cache,
            id,
            p,
            PageClass::Key,
            Arc::clone(&key),
            key_priority(g),
        );
        let admit_through = planted(Canary::AdmitReadThrough);
        for j in 0..last {
            let needed = need >> j & 1 == 1;
            if needed || (admit_through && held[j as usize].is_none()) {
                let rp = pages
                    .get(1 + j as usize)
                    .ok_or_else(|| corrupt("a short group read"))?;
                let rp = CachedPage::copied(None, rp, cache.frames());
                admit(
                    cache,
                    id,
                    p + 1 + j,
                    PageClass::Run,
                    Arc::clone(&rp),
                    Priority::Normal,
                );
                if needed {
                    held[j as usize] = Some(rp);
                }
            }
        }
        if let (Step::Found(f), Some(out)) = (&step, out) {
            let mut up = up;
            match value {
                Some(s) => match unpack_single(f, &s, &held, out, &mut up) {
                    Some(r) => r?,
                    None => fill_value(f, out, up, |out| {
                        out.reserve_exact(s.len());
                        for j in s.j0..=s.j1 {
                            s.copy(j, held[j as usize].as_deref(), out)?;
                        }
                        Ok(())
                    })?,
                },
                None => {
                    let kv = key
                        .view(self.kernels)
                        .ok_or_else(|| corrupt("a run page cached as a key page"))?;
                    self.value_into(f, &kv, cache, out, gap, sc, up)?;
                }
            }
        }
        // The pages this op admitted that the cache did not keep become
        // spares (slice 045).
        recycle(key);
        let mut m = need;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(rp) = held.get_mut(j).and_then(Option::take) {
                recycle(rp);
            }
        }
        Ok(step)
    }

    /// [`Table2::visit_group`] when every run page of the group is cached
    /// (held in `held`, by run page): the key page is read alone, straight
    /// into its frame, verified there and `resolve`d, then admitted (as
    /// the whole-group read admits nothing before `resolve`); a run value
    /// is copied from the held pages.
    #[allow(clippy::too_many_arguments)]
    fn visit_key_alone<C, R>(
        &self,
        g: &GroupLoc,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: u8,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
        up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
        held: &[Option<Arc<CachedPage>>],
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let key = self.read_key_frame(g, cache, sc, sep)?;
        let step = {
            let v = key
                .view(self.kernels)
                .ok_or_else(|| corrupt("a run page cached as a key page"))?;
            let step = resolve(&v)?;
            admit(
                cache,
                self.footer.object_id,
                g.page,
                PageClass::Key,
                Arc::clone(&key),
                key_priority(g),
            );
            if let (Step::Found(f), Some(out)) = (&step, out) {
                match f.value {
                    ValueLoc::Run { start, end } => {
                        let s = RunSpan::of(&v, start, end)?;
                        let mut up = up;
                        match unpack_single(f, &s, held, out, &mut up) {
                            Some(r) => r?,
                            None => fill_value(f, out, up, |out| {
                                out.reserve_exact(s.len());
                                for j in s.j0..=s.j1 {
                                    let page = held.get(j as usize).and_then(Option::as_deref);
                                    s.copy(j, page, out)?;
                                }
                                Ok(())
                            })?,
                        }
                    }
                    _ => self.value_into(f, &v, cache, out, gap, sc, up)?,
                }
            }
            step
        };
        recycle(key);
        Ok(step)
    }

    /// How a key page a point read loads is admitted (§I.3.3): an ILV
    /// table's `Normal` (IL8; with the get map a cold value is one read
    /// whether or not its key page is resident, so protection buys no read),
    /// a runs table's by [`key_priority`], as before.
    #[inline]
    fn point_key_priority(&self, g: &GroupLoc) -> Priority {
        if self.is_ilv() {
            Priority::Normal
        } else {
            key_priority(g)
        }
    }

    /// IL5 (design 06 §I.2.4, §I.2.5): key page `ordinal`'s get-map record,
    /// from its first byte to its map page's payload end (M1-M6 checked it
    /// at open). `None` on a runs table, a shell (no map) and past the last
    /// key page.
    #[inline]
    fn ilv_record(&self, ordinal: u32) -> Option<&[u8]> {
        let off = *self.level0.ilv_offsets.get(ordinal as usize)? as usize;
        let first = ilv_map_first(&self.footer)
            .ok()?
            .checked_sub(self.footer.filter_first)? as usize;
        let at = first.checked_mul(PAGE_SIZE)?.checked_add(off)?;
        let page_end = (at / PAGE_SIZE) * PAGE_SIZE + PAYLOAD_END;
        self.meta.get(at..page_end)
    }

    /// IL5/IL6 (design 06 §I.2.5): key page `ordinal` (at logical page `p`)
    /// of a Full table: its carried page from level 0 alone, walking back
    /// over the entries with no own page, at most 16; `None` when none is
    /// seen. Only the read count depends on it.
    #[inline]
    fn l0_carried(&self, ordinal: u32, p: u32) -> Option<u32> {
        let o = ordinal as usize;
        for k in 1..=ILV_WALK_MAX {
            let e = o.checked_sub(k)?;
            if *self.level0.runs.get(e)? > 0 {
                return p.checked_sub(k as u32);
            }
        }
        None
    }

    /// IL5 (design 06 §I.3.1 step 3): a cold value read's one read `[start,
    /// end)` of ILV key page `g`, or `None` for the key page alone:
    ///
    /// - record `0x00`, or no pair with the key's tag: `None`;
    /// - pairs with the tag: from `p − d` when any has bit 7, else `p`, to
    ///   `p + 1 + min(last, run)` (`last` their farthest own page);
    /// - `0xFF`, no map (a shell) or no tag: the fallback, from the walk's
    ///   carried page (else `p`) to the group's end;
    ///
    /// each only when it is `2..=interleave_get_pages` pages. The record
    /// only sizes the read: every page is still verified against the key
    /// page's `rhash` (L1).
    fn ilv_get_range(&self, g: &GroupLoc, ilv: IlvGet) -> Option<(u32, u32)> {
        let p = g.page;
        let run = u32::from(g.run);
        let cap = u32::from(self.ilv_get_pages).clamp(1, MAX_READ_PAGES as u32);
        let fits = |start: u32, end: u32| {
            end.checked_sub(start)
                .filter(|n| (2..=cap).contains(n))
                .map(|_| (start, end))
        };
        let fallback = || {
            let walk = if g.ordinal == SHELL_ORDINAL {
                ilv.walk
            } else {
                self.l0_carried(g.ordinal, p)
            };
            fits(walk.unwrap_or(p), p.checked_add(1 + run)?)
        };
        let Some((t, rec)) = ilv.tag.zip(self.ilv_record(g.ordinal)) else {
            return fallback();
        };
        let n = *rec.first()?;
        match n {
            ILV_REC_NONE => None,
            ILV_REC_UNLISTED => fallback(),
            n => {
                let d = u32::from(*rec.get(1)?);
                let pairs = rec.get(2..2 + 2 * usize::from(n))?;
                let (mut hit, mut carried, mut last) = (false, false, 0u32);
                for pair in pairs.as_chunks::<2>().0 {
                    if pair[0] == t {
                        hit = true;
                        carried |= pair[1] & 0x80 != 0;
                        last = last.max(u32::from(pair[1] & 0x7F));
                    }
                }
                if !hit {
                    return None;
                }
                let start = if carried && d > 0 {
                    p.checked_sub(d)?
                } else {
                    p
                };
                fits(start, p.checked_add(1 + last.min(run))?)
            }
        }
    }

    /// IL5 (design 06 §I.3.1 steps 3-5): the cold value read of ILV key page
    /// `g` in one read of `[start, end)` (`start ≤ p < end`):
    ///
    /// 1. The key page is verified (K1, K4, its level 0 entry) and
    ///    `resolve`d.
    /// 2. With `out` and a found out-of-line value, each of its pages is
    ///    taken from the cache when it holds it; else from the read, hashed
    ///    against the key page's `rhash[j]` (L2 a); else (a page outside
    ///    the read) left for step 4.
    /// 3. Only then are the key page and the pages taken from the read
    ///    admitted, all `Normal` (§I.3.3): an error admits nothing.
    /// 4. The value is copied, the pages outside the read read as a hit's
    ///    are ([`Table2::ilv_run_into`]).
    ///
    /// Every other page of the read is read-through: not verified, not
    /// admitted, never lent (L3), the key pages between a carried page and
    /// its user among them.
    #[allow(clippy::too_many_arguments)]
    fn visit_ilv<C, R>(
        &self,
        g: &GroupLoc,
        start: u32,
        end: u32,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: u8,
        sc: &mut ReadScratch,
        sep: Option<&Sep<'_>>,
        up: Option<&mut (dyn Unpack + '_)>,
        resolve: R,
    ) -> Result<Step>
    where
        C: Table2Cache + ?Sized,
        R: FnOnce(&KeyPageView<'_>) -> Result<Step>,
    {
        let id = self.footer.object_id;
        let k = self.kernels;
        let p = g.page;
        if start > p || end <= p || (end - start) as usize > MAX_READ_PAGES {
            return Err(corrupt("an ILV get read past its key page"));
        }
        let n = (end - start) as usize;
        let mut held: [Option<Arc<CachedPage>>; MAX_VALUE_PAGES] =
            [const { None }; MAX_VALUE_PAGES];
        // Bit i: page `j0 + i` of the value (logical page `lps[i]`) was
        // taken from the read.
        let mut fresh = 0u32;
        let mut lps = [0u32; MAX_VALUE_PAGES];
        let (step, key) = {
            let pages = sc.read(&*self.file, start, n)?;
            let kp = pages
                .get((p - start) as usize)
                .ok_or_else(|| corrupt("a short ILV get read"))?;
            let v = self.verify_key_page(kp, g, sep)?;
            let step = resolve(&v)?;
            let in_read = |lp: u32| (start..end).contains(&lp) && lp != p;
            let mut used = 0u64;
            if out.is_some()
                && let Step::Found(f) = &step
                && let ValueLoc::Run { start: a, end: b } = f.value
            {
                let sp = IlvSpan::of(&v, a, b)?;
                for j in sp.j0..=sp.j1 {
                    let i = (j - sp.j0) as usize;
                    let lp = v
                        .covered_page(j)
                        .filter(|&lp| lp < self.footer.group_pages)
                        .ok_or_else(|| corrupt("a covered page past the group region"))?;
                    if let Some(c) = cache.get(id, lp, PageClass::Run) {
                        held[i] = Some(run_hit(c)?);
                        continue;
                    }
                    let at = if in_read(lp) {
                        let want = v
                            .covered_hash(j)
                            .ok_or_else(|| corrupt("a covered page with no rhash entry"))?;
                        let rp = pages
                            .get((lp - start) as usize)
                            .ok_or_else(|| corrupt("a short ILV get read"))?;
                        if !ilv_page_ok(k, rp, want) {
                            return Err(corrupt(format!(
                                "value page {lp} does not match rhash[{j}] of the key page at {p}"
                            )));
                        }
                        count_check();
                        (lp - start) as usize
                    } else if planted(Canary::IlvMapRangeTrusted) {
                        // The canary: the record's range is trusted for the
                        // value's bytes, which are taken from the read
                        // where the record implies them, unchecked.
                        (lp.saturating_sub(start) as usize).min(n - 1)
                    } else {
                        continue;
                    };
                    fresh |= 1 << i;
                    lps[i] = lp;
                    used |= 1 << at;
                    held[i] = Some(CachedPage::copied(
                        None,
                        pages
                            .get(at)
                            .ok_or_else(|| corrupt("a short ILV get read"))?,
                        cache.frames(),
                    ));
                }
            }
            // The read-through canaries: a page of the read no value needed
            // verified (a covered page, against its `rhash`), or admitted.
            if planted(Canary::VerifyReadThrough) {
                for j in 0..v.ilv().map_or(0, |r| r.covered) {
                    if let (Some(lp), Some(want)) = (v.covered_page(j), v.covered_hash(j))
                        && in_read(lp)
                        && used >> (lp - start) & 1 == 0
                    {
                        let rp = pages
                            .get((lp - start) as usize)
                            .ok_or_else(|| corrupt("a short ILV get read"))?;
                        let _ = ilv_page_ok(k, rp, want);
                        count_check();
                    }
                }
            }
            if planted(Canary::AdmitReadThrough) {
                for (i, rp) in pages.iter().enumerate() {
                    let lp = start + i as u32;
                    if lp != p && used >> i & 1 == 0 {
                        let rp = CachedPage::copied(None, rp, cache.frames());
                        admit(cache, id, lp, PageClass::Run, rp, Priority::Normal);
                    }
                }
            }
            let key = CachedPage::copied(Some(v.detach()), kp, cache.frames());
            (step, key)
        };
        // Everything the operation needs from the read verified: admit the
        // key page, then the value's pages taken from the read.
        admit(
            cache,
            id,
            p,
            PageClass::Key,
            Arc::clone(&key),
            Priority::Normal,
        );
        let mut m = fresh;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(rp) = &held[i] {
                // A value page a point read needed (§I.3.3).
                admit(
                    cache,
                    id,
                    lps[i],
                    PageClass::Run,
                    Arc::clone(rp),
                    Priority::Normal,
                );
            }
        }
        let r = match (&step, out) {
            (Step::Found(f), Some(out)) => {
                let kv = key
                    .view(k)
                    .ok_or_else(|| corrupt("a run page cached as a key page"))?;
                match f.value {
                    ValueLoc::Run { start: a, end: b } => {
                        let packed = up.filter(|_| is_packed(f.kind)).map(|u| (f, u));
                        self.ilv_run_into(&kv, a, b, cache, out, gap, sc, &mut held, packed)
                    }
                    _ => self.value_into(f, &kv, cache, out, gap, sc, up),
                }
            }
            _ => Ok(()),
        };
        for h in held.iter_mut() {
            if let Some(p) = h.take() {
                recycle(p);
            }
        }
        recycle(key);
        r.map(|()| step)
    }

    /// The newest version of `key` at `snapshot`, tombstones included,
    /// through the fence, `cache` (a miss reads and verifies the key page
    /// alone, and checks it against its level 0 entry: page, `run`,
    /// `front`, last key and seq; a hit runs no check and derives nothing),
    /// K2/K3, and `CONT_NEXT` to the next key page at `p + 1 + run_pages`.
    pub fn get<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
    ) -> Result<Option<Found>> {
        self.point(key, snapshot, cache, None, None, None, None)
    }

    /// [`Table2::get_value_gap`] at the default gap, 1 (slice 044, ruling 1).
    pub fn get_value<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
    ) -> Result<Option<Found>> {
        self.get_value_gap(key, snapshot, cache, out, DEFAULT_READ_GAP_PAGES)
    }

    /// [`Table2::get`] and the value's bytes into `out` (cleared first) in
    /// one pass, at the reader gap `g` (slice 044a, design 04 §3.2): the
    /// key page found is used once, with no second cache lookup and no
    /// second check of the entry, and the value is copied once, from the
    /// pages into `out`, reserved to its length first.
    ///
    /// A key page that misses the cache is read with its whole run when the
    /// run is at most `min(g + 1, 63)` pages (one read up to the last run
    /// page not cached), else alone. A run value's pages come through
    /// `cache`; the missing ones are read in clusters whose inner gaps are
    /// at most `g` pages, one read each, verified against `rhash` and
    /// admitted `Normal`. A large value is read and verified. Pages a read
    /// moved that the value does not need are never verified, admitted or
    /// charged. A `g` above 63 reads as 63.
    pub fn get_value_gap<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
        g: u8,
    ) -> Result<Option<Found>> {
        out.clear();
        let gap = g.min(MAX_READ_GAP_PAGES);
        self.point(key, snapshot, cache, Some(out), Some(gap), None, None)
    }

    /// [`Table2::get_value_gap`] with `hash`, the caller's `key_hash(key)`
    /// (slice 045, item 4: the filter's hash, reused so the page search
    /// does not hash the key again). Same result, reads and admissions as
    /// `get_value_gap(key, snapshot, cache, out, g)` when `hash` is
    /// `key_hash(key)`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_value_hashed<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
        g: u8,
    ) -> Result<Option<Found>> {
        out.clear();
        let gap = g.min(MAX_READ_GAP_PAGES);
        self.point(key, snapshot, cache, Some(out), Some(gap), Some(hash), None)
    }

    /// Slice CD fix round (review finding 2, design 06 §5.2): as
    /// [`Table2::get_value_hashed`], with a packed value (kinds 2 and 5)
    /// decoded by `up` into `out` straight from its frame or cached page
    /// (a value that crosses pages through `up`'s gather scratch): `out`
    /// then holds exactly the value, never its stored bytes, and the
    /// stored bytes are not copied first.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_value_unpacked<C: Table2Cache + ?Sized>(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
        cache: &mut C,
        out: &mut Vec<u8>,
        g: u8,
        up: &mut (dyn Unpack + '_),
    ) -> Result<Option<Found>> {
        out.clear();
        let gap = g.min(MAX_READ_GAP_PAGES);
        self.point(
            key,
            snapshot,
            cache,
            Some(out),
            Some(gap),
            Some(hash),
            Some(up),
        )
    }

    /// The bytes of `found`'s value into `out` (cleared first): inline from
    /// the cached key page, a run range from the group's run pages (read and
    /// checked against `rhash` on a miss, then cached), a large extent read
    /// and verified; the key page read as [`Table2::get_value`] reads it. A
    /// `found` this table did not return may be `Corruption`, never a
    /// panic.
    pub fn read_value<C: Table2Cache + ?Sized>(
        &self,
        found: &Found,
        cache: &mut C,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        out.clear();
        let g = self.loc(found.group.ordinal)?;
        if g != found.group {
            return Err(corrupt("read_value: a group this table does not have"));
        }
        let mut sc = ReadScratch::new();
        let check = |v: &KeyPageView<'_>| {
            let i = usize::from(found.index);
            if i >= v.len()
                || v.value(i) != found.value
                || v.seq_at(i) != found.seq
                || v.kind_at(i) != found.kind
            {
                return Err(corrupt("read_value: an entry this table did not return"));
            }
            Ok(Step::Found(*found))
        };
        // IL5: no tag, so an ILV key page's miss reads by the fallback.
        self.visit(
            &g,
            cache,
            Some(out),
            Some(DEFAULT_READ_GAP_PAGES),
            &mut sc,
            None,
            IlvGet::default(),
            None,
            check,
        )?;
        Ok(())
    }

    /// The value of `found`, an entry of key page `v`, into `out` (empty),
    /// reserved to its length first: inline from the key page (P3 first),
    /// a run range by [`Table2::run_into`], a large extent read and
    /// verified.
    ///
    /// Slice CD fix round (finding 2): with `up`, a packed value is decoded
    /// into `out` instead: an inline one straight from the key page's
    /// frame, a run one as [`Table2::run_into`] and
    /// [`Table2::ilv_run_into`] say.
    #[allow(clippy::too_many_arguments)]
    fn value_into<C: Table2Cache + ?Sized>(
        &self,
        found: &Found,
        v: &KeyPageView<'_>,
        cache: &mut C,
        out: &mut Vec<u8>,
        gap: u8,
        sc: &mut ReadScratch,
        up: Option<&mut (dyn Unpack + '_)>,
    ) -> Result<()> {
        // One shift: a raw kind takes the paths it took before.
        let up = up.filter(|_| is_packed(found.kind));
        match found.value {
            ValueLoc::None => Ok(()),
            ValueLoc::Inline { start, end } => {
                let page = v.page_bytes();
                let b = page
                    .get(start..end)
                    .ok_or_else(|| corrupt("an inline range past the page"))?;
                if prefetch_on() {
                    prefetch_lines(Point::P3, page, start, b.len().min(VALUE_PREFETCH_BYTES));
                }
                if let Some(up) = up {
                    return up.unpack(u16::from(found.dict), b, out);
                }
                out.reserve_exact(b.len());
                out.extend_from_slice(b);
                Ok(())
            }
            ValueLoc::Large(r) => {
                if up.is_some() {
                    return Err(corrupt("a packed kind with a large value's location"));
                }
                self.read_large_into(&r, out)
            }
            ValueLoc::Run { start, end } if self.is_ilv() => {
                let mut held = [const { None }; MAX_VALUE_PAGES];
                let packed = up.map(|u| (found, u));
                self.ilv_run_into(v, start, end, cache, out, gap, sc, &mut held, packed)
            }
            ValueLoc::Run { start, end } => {
                let packed = up.map(|u| (found, u));
                self.run_into(v, start, end, cache, out, gap, sc, packed)
            }
        }
    }

    /// IL4 (design 06 §I.2.5, rule I1): whether the table is an ILV table
    /// (its footer has `ILV_TABLE`), from the footer it opened.
    #[inline]
    pub(crate) fn is_ilv(&self) -> bool {
        self.footer.ilv_map_pages > 0
    }

    /// IL4/IL5 (design 06 §I.3, L1 and L2; §I.3.1 step 2): out-of-line
    /// value `[start, end)` of ILV key page `v`'s range into `out`: bytes
    /// `[head + start, head + end)` of the covered pages (the page map, I4).
    /// `held` holds the pages the caller already has (a cold read's,
    /// verified and admitted); each other page is taken from the cache as
    /// `Run` (L2 b), and the missing ones are read in clusters whose inner
    /// gaps (pages strictly between two of them, key pages included) are at
    /// most `gap` pages, one read each, in page order. A cluster's missing
    /// pages are hashed against `v`'s `rhash[j]` (L2 a), each once, before
    /// any is admitted (`Normal`) or lent; the cluster's other pages are
    /// read-through. `held` is emptied.
    ///
    /// Slice CD fix round (finding 2): with `packed` (the found packed
    /// entry and the read's decode hook), the value is decoded into `out`:
    /// straight from its page when it lies in one, else from the hook's
    /// gather scratch its pieces are copied into.
    #[allow(clippy::too_many_arguments)]
    fn ilv_run_into<C: Table2Cache + ?Sized>(
        &self,
        v: &KeyPageView<'_>,
        start: u32,
        end: u32,
        cache: &mut C,
        out: &mut Vec<u8>,
        gap: u8,
        sc: &mut ReadScratch,
        held: &mut [Option<Arc<CachedPage>>; MAX_VALUE_PAGES],
        packed: Option<(&Found, &mut (dyn Unpack + '_))>,
    ) -> Result<()> {
        let r = self.ilv_run_fill(v, start, end, cache, gap, sc, held);
        let r = r.and_then(|sp| {
            let piece = |j: u32| {
                let (lo, hi) = sp.piece(j);
                held.get((j - sp.j0) as usize)
                    .and_then(Option::as_deref)
                    .filter(|p| p.class() == PageClass::Run)
                    .and_then(|p| p.bytes().get(lo..hi))
                    .ok_or_else(|| corrupt("a value page missing, or past its page"))
            };
            let copy = |out: &mut Vec<u8>| {
                out.reserve_exact((sp.e - sp.s) as usize);
                for j in sp.j0..=sp.j1 {
                    out.extend_from_slice(piece(j)?);
                }
                Ok(())
            };
            match packed {
                None => copy(out),
                Some((f, up)) if sp.j0 == sp.j1 => up.unpack(u16::from(f.dict), piece(sp.j0)?, out),
                Some((f, up)) => {
                    copy(up.gather())?;
                    up.unpack_gathered(u16::from(f.dict), out)
                }
            }
        });
        for h in held.iter_mut() {
            if let Some(p) = h.take() {
                recycle(p);
            }
        }
        r
    }

    /// [`Table2::ilv_run_into`]'s pages: every page of the value into
    /// `held`, from the cache or read in clusters, verified and admitted.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn ilv_run_fill<C: Table2Cache + ?Sized>(
        &self,
        v: &KeyPageView<'_>,
        start: u32,
        end: u32,
        cache: &mut C,
        gap: u8,
        sc: &mut ReadScratch,
        held: &mut [Option<Arc<CachedPage>>; MAX_VALUE_PAGES],
    ) -> Result<IlvSpan> {
        let id = self.footer.object_id;
        let k = self.kernels;
        let sp = IlvSpan::of(v, start, end)?;
        let n = (sp.j1 - sp.j0 + 1) as usize;
        let mut lps = [0u32; MAX_VALUE_PAGES];
        let mut missing = 0u32;
        for i in 0..n {
            let j = sp.j0 + i as u32;
            lps[i] = v
                .covered_page(j)
                .filter(|&lp| lp < self.footer.group_pages)
                .ok_or_else(|| corrupt("a covered page past the group region"))?;
            if i > 0 && lps[i] <= lps[i - 1] {
                return Err(corrupt("covered pages out of order"));
            }
            if held[i].is_some() {
                continue;
            }
            let (lo, hi) = sp.piece(j);
            let hint = (hi - lo).min(VALUE_PREFETCH_BYTES);
            match cache.get_at(id, lps[i], PageClass::Run, lo, hint) {
                Some(p) => held[i] = Some(run_hit(p)?),
                None => missing |= 1 << i,
            }
        }
        if prefetch_on()
            && let Some(p) = &held[0]
        {
            let (lo, hi) = sp.piece(sp.j0);
            prefetch_lines(
                Point::P3,
                p.bytes(),
                lo,
                (hi - lo).min(VALUE_PREFETCH_BYTES),
            );
        }
        // Covered pages ascend (the carried page, then own pages): a
        // cluster is missing pages whose logical gaps are at most `gap`,
        // within one 64-page read.
        let mut a = 0usize;
        while a < n {
            if missing >> a & 1 == 0 {
                a += 1;
                continue;
            }
            let mut b = a;
            for m in a + 1..n {
                if missing >> m & 1 == 0 {
                    continue;
                }
                // Ascending (checked above).
                let inner = lps[m] - lps[b] - 1;
                let len = lps[m] - lps[a] + 1;
                if inner > u32::from(gap) || len as usize > MAX_READ_PAGES {
                    break;
                }
                b = m;
            }
            if a == b {
                // One missing page: read straight into a frame, verified
                // there and admitted as read (slice 045).
                let want = v
                    .covered_hash(sp.j0 + a as u32)
                    .ok_or_else(|| corrupt("a covered page with no rhash entry"))?;
                let mut rp = sc.read_frame(&*self.file, lps[a], cache.frames())?;
                if !ilv_page_ok(k, rp.bytes(), want) {
                    recycle(rp);
                    return Err(corrupt(format!(
                        "value page {} does not match rhash[{}] of the key page at {}",
                        lps[a],
                        sp.j0 + a as u32,
                        v.page_no()
                    )));
                }
                count_check();
                sc.before_admit(&mut rp);
                // A value page a point read needed (§I.3.3).
                admit(
                    cache,
                    id,
                    lps[a],
                    PageClass::Run,
                    Arc::clone(&rp),
                    Priority::Normal,
                );
                held[a] = Some(rp);
                a = b + 1;
                continue;
            }
            let first = lps[a];
            let pages = sc.read(&*self.file, first, (lps[b] - first + 1) as usize)?;
            let page = |i: usize| {
                pages
                    .get((lps[i] - first) as usize)
                    .ok_or_else(|| corrupt("a short value read"))
            };
            for i in a..=b {
                if missing >> i & 1 == 1 {
                    let want = v
                        .covered_hash(sp.j0 + i as u32)
                        .ok_or_else(|| corrupt("a covered page with no rhash entry"))?;
                    if !ilv_page_ok(k, page(i)?, want) {
                        return Err(corrupt(format!(
                            "value page {} does not match rhash[{}] of the key page at {}",
                            lps[i],
                            sp.j0 + i as u32,
                            v.page_no()
                        )));
                    }
                    count_check();
                }
            }
            for i in a..=b {
                if missing >> i & 1 == 1 {
                    let rp = CachedPage::copied(None, page(i)?, cache.frames());
                    // A value page a point read needed (§I.3.3).
                    admit(
                        cache,
                        id,
                        lps[i],
                        PageClass::Run,
                        Arc::clone(&rp),
                        Priority::Normal,
                    );
                    held[i] = Some(rp);
                }
            }
            a = b + 1;
        }
        Ok(sp)
    }

    /// Run value `[start, end)` of key page `v`'s group into `out`
    /// (design 04 §3.2 "Run page miss"): each of its pages is looked up as
    /// `Run` (P3 on the first, if cached); the missing ones are read in
    /// clusters whose inner gaps are at most `gap` pages, one read each, in
    /// page order. A cluster's missing pages are verified against `rhash`
    /// (each once), then admitted `Normal` and copied; a cached page inside
    /// a cluster is served from the cache, its bytes in the read dropped
    /// unchecked. An error admits nothing from the cluster it is in.
    ///
    /// Slice CD fix round (finding 2): with `packed` (the found packed
    /// entry and the read's decode hook), the value is decoded into `out`:
    /// straight from its cached page when it lies in one, else from the
    /// hook's gather scratch its pieces are copied into as above.
    #[allow(clippy::too_many_arguments)]
    fn run_into<C: Table2Cache + ?Sized>(
        &self,
        v: &KeyPageView<'_>,
        start: u32,
        end: u32,
        cache: &mut C,
        out: &mut Vec<u8>,
        gap: u8,
        sc: &mut ReadScratch,
        packed: Option<(&Found, &mut (dyn Unpack + '_))>,
    ) -> Result<()> {
        let s = RunSpan::of(v, start, end)?;
        let id = self.footer.object_id;
        let n = s.j1 - s.j0 + 1;
        // The run lies below `group_pages` (K4's group rule).
        let first = v
            .page_no()
            .checked_add(1 + s.j0)
            .filter(|f| f.checked_add(n).is_some())
            .ok_or_else(|| corrupt("a run past 2^32 pages"))?;
        let mut held: [Option<Arc<CachedPage>>; MAX_VALUE_PAGES] =
            [const { None }; MAX_VALUE_PAGES];
        let mut missing = 0u32;
        for i in 0..n {
            // The value's piece of the page, hinted from the cache entry
            // (slice 045).
            let (lo, hi) = s.piece(s.j0 + i);
            let hint = (hi - lo).min(VALUE_PREFETCH_BYTES);
            match cache.get_at(id, first + i, PageClass::Run, lo, hint) {
                Some(p) => held[i as usize] = Some(run_hit(p)?),
                None => missing |= 1 << i,
            }
        }
        if prefetch_on()
            && let Some(p) = &held[0]
        {
            let (lo, hi) = s.piece(s.j0);
            prefetch_lines(
                Point::P3,
                p.bytes(),
                lo,
                (hi - lo).min(VALUE_PREFETCH_BYTES),
            );
        }
        let out = match packed {
            None => out,
            Some((f, up)) if n == 1 && missing == 0 => {
                // In one cached page: decoded from it, no copy.
                let b = s.bytes_in(s.j0, held[0].as_deref())?;
                return up.unpack(u16::from(f.dict), b, out);
            }
            Some((f, up)) if n == 1 => {
                // Slice OPT1 (speed item 5): in one page not cached: read
                // straight into a frame, verified and admitted as
                // `run_copy` does, and decoded from it: no gather scratch.
                let mut rp = sc.read_frame(&*self.file, first, cache.frames())?;
                if let Err(e) = v.verify_run_page(s.j0, rp.bytes()) {
                    recycle(rp);
                    return Err(e);
                }
                count_check();
                sc.before_admit(&mut rp);
                let r = s
                    .bytes_in(s.j0, Some(&*rp))
                    .and_then(|b| up.unpack(u16::from(f.dict), b, out));
                // A run page a point read needed (slice 043), verified.
                admit(
                    cache,
                    id,
                    first,
                    PageClass::Run,
                    Arc::clone(&rp),
                    Priority::Normal,
                );
                recycle(rp);
                return r;
            }
            Some((f, up)) => {
                self.run_copy(v, &s, first, n, missing, &held, cache, up.gather(), gap, sc)?;
                return up.unpack_gathered(u16::from(f.dict), out);
            }
        };
        self.run_copy(v, &s, first, n, missing, &held, cache, out, gap, sc)
    }

    /// [`Table2::run_into`]'s copy: the value's pieces into `out`, from
    /// `held` (the cached pages) and from reads of the `missing` ones.
    #[allow(clippy::too_many_arguments)]
    fn run_copy<C: Table2Cache + ?Sized>(
        &self,
        v: &KeyPageView<'_>,
        s: &RunSpan,
        first: u32,
        n: u32,
        missing: u32,
        held: &[Option<Arc<CachedPage>>; MAX_VALUE_PAGES],
        cache: &mut C,
        out: &mut Vec<u8>,
        gap: u8,
        sc: &mut ReadScratch,
    ) -> Result<()> {
        let id = self.footer.object_id;
        out.reserve_exact(s.len());
        let mut i = 0u32;
        while let Some((a, b)) = next_cluster(missing, i, gap) {
            for c in i..a {
                s.copy(s.j0 + c, held[c as usize].as_deref(), out)?;
            }
            if a == b {
                // One missing page: read straight into a frame, verified
                // there and admitted as read (slice 045).
                let mut rp = sc.read_frame(&*self.file, first + a, cache.frames())?;
                if let Err(e) = v.verify_run_page(s.j0 + a, rp.bytes()) {
                    recycle(rp);
                    return Err(e);
                }
                count_check();
                sc.before_admit(&mut rp);
                s.copy(s.j0 + a, Some(&*rp), out)?;
                // A run page a point read needed (slice 043).
                admit(
                    cache,
                    id,
                    first + a,
                    PageClass::Run,
                    Arc::clone(&rp),
                    Priority::Normal,
                );
                recycle(rp);
                i = b + 1;
                continue;
            }
            let pages = sc.read(&*self.file, first + a, (b - a + 1) as usize)?;
            let page = |c: u32| {
                pages
                    .get((c - a) as usize)
                    .ok_or_else(|| corrupt("a short run read"))
            };
            for c in a..=b {
                if missing >> c & 1 == 1 {
                    v.verify_run_page(s.j0 + c, page(c)?)?;
                    count_check();
                }
            }
            for c in a..=b {
                if missing >> c & 1 == 1 {
                    let rp = page(c)?;
                    let (lo, hi) = s.piece(s.j0 + c);
                    out.extend_from_slice(
                        rp.get(lo..hi)
                            .ok_or_else(|| corrupt("a run range past its page"))?,
                    );
                    let rp = CachedPage::copied(None, rp, cache.frames());
                    // A run page a point read needed (slice 043).
                    admit(
                        cache,
                        id,
                        first + c,
                        PageClass::Run,
                        Arc::clone(&rp),
                        Priority::Normal,
                    );
                    recycle(rp);
                } else {
                    s.copy(s.j0 + c, held[c as usize].as_deref(), out)?;
                }
            }
            i = b + 1;
        }
        for c in i..n {
            s.copy(s.j0 + c, held[c as usize].as_deref(), out)?;
        }
        Ok(())
    }

    /// Slice MEM-2: the large extent `r` of this table, unread: a
    /// compaction's output copies it at its `finish`.
    fn large_input(&self, r: &LargeRef) -> Result<LargeInput> {
        large_extent_pages(r, self.footer.large_pages)?;
        let first = self
            .footer
            .large_first
            .checked_add(r.first_page)
            .ok_or_else(|| corrupt("a large extent past 2^32"))?;
        let file = Arc::clone(&self.file);
        Ok(LargeInput::new(
            file,
            self.footer.object_id,
            self.seed,
            first,
            r,
        ))
    }

    /// Reads and verifies the large extent `r` into `out` (replacing it).
    fn read_large_into(&self, r: &LargeRef, out: &mut Vec<u8>) -> Result<()> {
        let pages = large_extent_pages(r, self.footer.large_pages)?;
        let first = u64::from(self.footer.large_first) + u64::from(r.first_page);
        let mut ext = vec![[0u8; PAGE_SIZE]; pages as usize];
        self.file
            .read_exact_at(first * PAGE_SIZE as u64, ext.as_flattened_mut())?;
        // `read_large` addresses the region from its first page: give it
        // the extent as a region of its own, starting at the extent's
        // logical page, so directory trailers check their true `page_no`.
        let ctx = TableContext {
            group_pages: u32::try_from(first).map_err(|_| corrupt("a large extent past 2^32"))?,
            large_pages: pages as u32,
            ..self.context()
        };
        let local = LargeRef {
            first_page: 0,
            ..*r
        };
        *out = read_large(&local, &ext, &ctx)?;
        Ok(())
    }

    /// An iterator over every entry in internal order, reading the file
    /// directly (read-ahead, every group verified when reached).
    pub fn iter(&self) -> Table2Iter<'_, PageCache> {
        Table2Iter::new(self, None)
    }

    /// An iterator over every entry in internal order, reading through
    /// `cache` (as v1's iterator reads through its block cache): hits run
    /// no check; a miss reads ahead, verifies and inserts.
    pub fn iter_cached<'t, C: Table2Cache + ?Sized>(
        &'t self,
        cache: &'t mut C,
    ) -> Table2Iter<'t, C> {
        Table2Iter::new(self, Some(cache))
    }

    /// As [`Table2::iter`] (`cache` `None`) or [`Table2::iter_cached`],
    /// owning what it reads: `table` lends the table (an `Arc<Table2>`, or
    /// an owner's handle that keeps it open) and `cache` the cache, both
    /// held for the iterator's life and dropped with it (slice 040 review
    /// M1).
    pub fn owning_iter<'t, T: Borrow<Table2>, C: Table2Cache>(
        table: T,
        cache: Option<C>,
    ) -> Table2Iter<'t, C, T, C> {
        Table2Iter::new(table, cache)
    }
}

// ───────────────────────────── shells (slice 050) ─────────────────────────────

/// The two pages at a table's end, read in one 8 KiB read (slice 050, F1):
/// the footer, verified, and the root index page in a frame of its own,
/// verified, with its layout. A shell is this; a Full load reads the
/// region after it.
pub(crate) struct Tail {
    footer: Footer,
    seed: u64,
    cutoffs: Cutoffs,
    /// `None` on an entry-free table (slice 049a): it has no index.
    root: Option<Arc<CachedPage>>,
    /// Slice 049a: the decoded range-tombstone section, once
    /// [`Table2::read_section`] (or a demotion) set it.
    range_dels: Option<Arc<FragList>>,
}

impl Tail {
    /// The verified footer.
    pub(crate) fn footer(&self) -> &Footer {
        &self.footer
    }
}

/// A [`Table2Cache`] that holds nothing: a shell's iterator reads its index
/// pages through it when it reads with no cache (compaction's inputs).
struct NoCache;

impl Table2Cache for NoCache {
    fn get(&mut self, _: u64, _: u32, _: PageClass) -> Option<Arc<CachedPage>> {
        None
    }

    fn insert(&mut self, _: u64, _: u32, _: PageClass, _: Arc<CachedPage>) {}
}

/// An entry buffer with room for the longest key.
fn scratch_entry() -> PageEntry {
    PageEntry {
        key: Vec::with_capacity(MAX_KEY_LEN),
        seq: 0,
        kind: ValueKind::Inline,
        same_key: false,
        value: ValueLoc::None,
    }
}

/// An index page a shell's walk holds (fix round, R1): the shell's root,
/// borrowed (no count of the shared root's `Arc` moves per get), or a page
/// from the cache or the file.
enum Held<'s> {
    Root(&'s Arc<CachedPage>),
    Page(Arc<CachedPage>),
}

impl Held<'_> {
    /// The page.
    #[inline]
    fn page(&self) -> &CachedPage {
        match self {
            Held::Root(r) => r,
            Held::Page(p) => p,
        }
    }

    /// The page as a handle of its own.
    fn into_arc(self) -> Arc<CachedPage> {
        match self {
            Held::Root(r) => Arc::clone(r),
            Held::Page(p) => p,
        }
    }

    /// Lets the page go: a page of its own becomes a spare frame when no
    /// one else holds it; the root stays the shell's.
    #[inline]
    fn release(self) {
        if let Held::Page(p) = self {
            recycle(p);
        }
    }
}

/// The lower bound a shell's descent checks a child page's first entry
/// against (B3 rule 2), in place: none (the leftmost path), entry `b` of
/// the parent page, or entry `b` of a page further up.
enum Bound<'s> {
    None,
    InParent(usize),
    Above(Held<'s>, usize),
}

impl Bound<'_> {
    fn release(self) {
        if let Bound::Above(h, _) = self {
            h.release();
        }
    }
}

/// Where a shell's walk is on index level 0 (B, D): a level 0 page (with
/// its layout), its entry `i`, and the logical page of entry `i`'s key
/// page.
struct L0At<'s> {
    page: Held<'s>,
    i: usize,
    at: u32,
}

/// Entries `[0, i)` of a level 0 page's value heap `vh` (`[run, front]`
/// each): `Σ run`. Eight bytes at a time, the four `run` bytes of each
/// word summed in 16-bit lanes (at most 64 words a round, so no lane
/// carries), then the tail. Equal to the bytewise sum
/// (`sum_runs_scalar`, the oracle).
#[inline]
fn sum_runs(vh: &[u8], i: usize) -> u64 {
    const RUN_BYTES: u64 = 0x00FF_00FF_00FF_00FF;
    let bytes = vh.get(..2 * i).unwrap_or(vh);
    let (words, tail) = bytes.as_chunks::<8>();
    let mut total = 0u64;
    for round in words.chunks(64) {
        let mut acc = 0u64;
        for w in round {
            acc += u64::from_le_bytes(*w) & RUN_BYTES;
        }
        total += (acc & 0xFFFF) + ((acc >> 16) & 0xFFFF) + ((acc >> 32) & 0xFFFF) + (acc >> 48);
    }
    total + tail.iter().step_by(2).map(|&r| u64::from(r)).sum::<u64>()
}

/// The bytewise oracle of [`sum_runs`].
#[cfg(test)]
fn sum_runs_scalar(vh: &[u8], i: usize) -> u64 {
    vh.iter()
        .step_by(2)
        .take(i)
        .map(|&r| u64::from(r))
        .sum::<u64>()
}

/// The most index pages one walk holds back from the cache ([`Fresh`]).
const FRESH_PAGES: usize = 8;

/// Index pages a shell's walk read from the file and verified, not yet
/// admitted (slice 050): a page passes its own checks when read, but the
/// path checks against its parent (B3 rules 1 and 2), its successor
/// checks (B4) and the key page's check against its level 0 entry (rule
/// 4) come after, so a walk admits its pages only once it succeeds; a
/// failed walk caches none of them, and the next read of the page reads
/// and fails again. A fixed array: no allocation. A walk that reads more
/// pages than it holds admits the oldest early (they passed every check
/// so far).
struct Fresh {
    pages: [Option<(u32, Arc<CachedPage>)>; FRESH_PAGES],
    n: usize,
}

impl Fresh {
    fn new() -> Fresh {
        Fresh {
            pages: [const { None }; FRESH_PAGES],
            n: 0,
        }
    }

    /// Holds index page `no` (`page`) back; admits the held ones first if
    /// the array is full.
    fn push<C: Table2Cache + ?Sized>(
        &mut self,
        cache: &mut C,
        id: u64,
        no: u32,
        page: &Arc<CachedPage>,
    ) {
        if self.n == FRESH_PAGES {
            self.admit(cache, id);
        }
        if let Some(slot) = self.pages.get_mut(self.n) {
            *slot = Some((no, Arc::clone(page)));
            self.n += 1;
        }
    }

    /// Admits every held page to `cache` as `Meta`; a page the insert
    /// evicts (or did not keep) becomes a spare when no one else holds it.
    fn admit<C: Table2Cache + ?Sized>(&mut self, cache: &mut C, id: u64) {
        for slot in self.pages.iter_mut().take(self.n) {
            if let Some((no, page)) = slot.take()
                && let Some(old) =
                    cache.insert_meta(id, no, MetaClass::Index, page, meta_priority())
            {
                recycle_into(old, cache.frames());
            }
        }
        self.n = 0;
    }

    /// Drops every held page (a failed walk).
    fn discard(&mut self) {
        for slot in self.pages.iter_mut().take(self.n) {
            if let Some((_, page)) = slot.take() {
                recycle(page);
            }
        }
        self.n = 0;
    }
}

/// How a shell's metadata pages are admitted: `Meta` (slice 050, E).
#[inline]
fn meta_priority() -> Priority {
    if planted(Canary::MetaAdmittedNormal) {
        Priority::Normal
    } else {
        Priority::Meta
    }
}

/// The index context of a table with footer `f` and seed `seed`.
fn index_context_of(f: &Footer, seed: u64) -> IndexContext {
    IndexContext {
        object_id: f.object_id,
        seed,
        group_pages: f.group_pages,
        index_first: f.index_first,
        index_pages: f.index_pages,
        index_levels: f.index_levels,
    }
}

/// Verifies `page` as index page `no` at `level` of the table with footer
/// `f` (slice 050, B2): `parse_index_page`'s checks (the trailer, the
/// `GB2` page rules, the index kind rule, `ilevel`, the children's bounds),
/// and at level 0 every value 2 bytes. Its layout.
fn verify_index_page(
    f: &Footer,
    seed: u64,
    k: &'static Kernels,
    page: &PageBuf,
    no: u32,
    level: u8,
) -> Result<ViewMeta> {
    if level >= f.index_levels {
        return Err(corrupt(format!(
            "index page {no}: level {level} is not below index_levels"
        )));
    }
    let v = KeyPageView::parse_index(page, no, level, f.object_id, seed, k)?;
    crate::page::index::check_children(&v, page, level, &index_context_of(f, seed))?;
    if level == 0 && v.vheap().len() != 2 * v.len() {
        return Err(corrupt(format!(
            "index page {no}: a level 0 value that is not 2 bytes"
        )));
    }
    if v.is_empty() {
        return Err(corrupt(format!("index page {no}: no entries")));
    }
    Ok(v.detach())
}

/// Verifies `page` as the root of the table with footer `f` (slice 050,
/// A): an index page at `index_levels − 1`, the only page of its level
/// (`CONT_PREV` and `CONT_NEXT` clear), whose last separator is the
/// footer's `largest`. Its layout.
fn verify_root(f: &Footer, seed: u64, k: &'static Kernels, page: &PageBuf) -> Result<ViewMeta> {
    let level = f
        .index_levels
        .checked_sub(1)
        .ok_or_else(|| corrupt("footer: no index levels"))?;
    let meta = verify_index_page(f, seed, k, page, f.index_root, level)?;
    let v = KeyPageView::attach(page, k, meta);
    if v.cont_prev() || v.cont_next() {
        return Err(corrupt("the index root: CONT_PREV or CONT_NEXT set"));
    }
    if v.cmp_key(v.len() - 1, &f.largest) != Ordering::Equal {
        return Err(corrupt("footer: largest is not the index root's last key"));
    }
    Ok(meta)
}

/// Verifies `GF2` filter page `q` of plane `p` (logical page
/// `filter_first + p × filter_pages_per_plane + q`), held as `b`: its
/// trailer, layout, hash, `planes`, `plane`, `n_blocks`, `first_block = q
/// S`, `slots = min(S, n_blocks − first_block)`, and zeros in the reserved
/// bytes, the unused slots and up to `0xFE8` (design 03 §1.6). Slice 050:
/// the per-page part of [`check_filter`], which a shell runs on each
/// filter page it reads.
fn check_filter_page(
    f: &Footer,
    b: &PageBuf,
    p: u32,
    q: u32,
    seed: u64,
    k: &Kernels,
) -> Result<()> {
    let planes = u32::from(f.filter_planes);
    let per = FILTER_SLOTS_PER_PLANE * planes;
    let slot_bytes = 32 / planes as usize;
    let no = f.filter_first + p * f.filter_pages_per_plane + q;
    check_trailer(b, seed, f.object_id, no, PAGE_TYPE_FILTER, "filter page", k)?;
    let first = q * per;
    let slots = per.min(f.filter_blocks.saturating_sub(first));
    let unused = G_SLOTS_AT + slots as usize * slot_bytes;
    let ok = b[G_LAYOUT] == GF2_LAYOUT
        && b[G_HASH] == FILTER_HASH_XXH3
        && u32::from(b[G_PLANES]) == planes
        && u32::from(b[G_PLANE]) == p
        && le32(b, G_N_BLOCKS) == f.filter_blocks
        && le32(b, G_FIRST_BLOCK) == first
        && u32::from(le16(b, G_SLOTS)) == slots
        && zero(k, &b[G_RESERVED..G_SLOTS_AT])
        && unused <= PAYLOAD_END
        && zero(k, &b[unused..PAYLOAD_END]);
    if !ok {
        return Err(corrupt(format!(
            "filter page at {no}: a header field, an unused slot or a reserved byte is wrong"
        )));
    }
    Ok(())
}

impl Table2 {
    /// Slice 050 (A, F1): reads table `file`'s last two pages, `[pages − 2,
    /// pages)`, in one 8 KiB read, and verifies them: the footer (bound to
    /// `identity` and `pages`, as `open` checks it) and the root index page
    /// ([`verify_root`]). A file whose length is not `pages × 4096` is
    /// `Corruption` before any read.
    pub(crate) fn read_tail(
        file: &dyn ReadableFile,
        pages: u32,
        identity: &ObjectIdentity,
        k: &'static Kernels,
    ) -> Result<Tail> {
        let len = u64::from(pages) * PAGE_SIZE as u64;
        if pages < 2 || file.len() != len {
            return Err(corrupt(format!(
                "the file holds {} bytes, the manifest says {pages} pages",
                file.len()
            )));
        }
        let mut b = [[0u8; PAGE_SIZE]; 2];
        file.read_exact_at(
            u64::from(pages - 2) * PAGE_SIZE as u64,
            b.as_flattened_mut(),
        )?;
        let [root, fp] = &b;
        let named = |e| in_table(e, file, identity.object_id);
        let footer = parse_footer_with(fp, pages, identity, k).map_err(named)?;
        let seed = identity.seed();
        let cutoffs = Cutoffs::new(
            usize::from(footer.inline_max),
            usize::from(footer.old_inline_max),
        )
        .map_err(|_| corrupt("footer: (C, O) out of range"))?;
        // Slice 049a: an entry-free table has no root; only the footer is
        // verified (the page before it is the section's last).
        if footer.entries == 0 {
            return Ok(Tail {
                footer,
                seed,
                cutoffs,
                root: None,
                range_dels: None,
            });
        }
        // `parse_footer` tiled the index up to the footer: its last page,
        // the root, is the page before.
        if footer.index_root != pages - 2 {
            return Err(corrupt("footer: the index root is not the page before it"));
        }
        let meta = verify_root(&footer, seed, k, root).map_err(named)?;
        Ok(Tail {
            footer,
            seed,
            cutoffs,
            root: Some(CachedPage::filled(Some(meta), root)),
            range_dels: None,
        })
    }

    /// Slice 049a (decision 1): reads the range-tombstone section of a
    /// shell whose footer `tail` verified, `[rd_first, index_first)`, in
    /// one read, and decodes it into `tail` ([`decode_section`]). No read
    /// when the flag is clear. The caller charges the list's columns
    /// (`shell_charge` holds them) first.
    pub(crate) fn read_section(
        file: &dyn ReadableFile,
        tail: &mut Tail,
        k: &Kernels,
    ) -> Result<()> {
        let f = &tail.footer;
        let Some(rd) = &f.rd else {
            return Ok(());
        };
        let first = rd_first(f)?;
        let block = file.read_block(
            u64::from(first) * PAGE_SIZE as u64,
            rd.pages as usize * PAGE_SIZE,
            None,
        )?;
        let (pages, rest) = block.as_chunks::<PAGE_SIZE>();
        if !rest.is_empty() {
            return Err(corrupt("range tombstones: a short read of the section"));
        }
        let list = decode_section(f, rd, pages, first, tail.seed, k)?;
        tail.range_dels = Some(Arc::new(list));
        Ok(())
    }

    /// Slice 050 (A): the table of `tail` held as a shell. No I/O.
    /// `wanted` is the charge the table would take Full.
    /// Slice 049a: a flagged table's `tail` holds its decoded section
    /// ([`Table2::read_section`]), else `Corruption`.
    pub(crate) fn shell_of(
        tail: Tail,
        file: Arc<dyn ReadableFile>,
        kernels: &'static Kernels,
        stats: Arc<MetaPageStats>,
        wanted: u64,
    ) -> Result<Table2> {
        if tail.footer.rd.is_some() != tail.range_dels.is_some() {
            return Err(corrupt("a shell without its range-tombstone section"));
        }
        let empty = AlignedBuf::zeroed(0, PAGE_SIZE)?;
        Ok(Table2 {
            footer: tail.footer,
            seed: tail.seed,
            cutoffs: tail.cutoffs,
            file,
            kernels,
            meta: BlockBuf::new(empty, 0, 0)?,
            level0: Level0::default(),
            fence: Fence::Shell(Box::new(Shell {
                root: tail.root,
                stats,
                wanted: std::sync::atomic::AtomicU64::new(wanted),
                promote_failed: std::sync::atomic::AtomicBool::new(false),
            })),
            range_dels: tail.range_dels,
            ilv_get_pages: DEFAULT_ILV_GET_PAGES,
        })
    }

    /// Slice 050 (F1, F2): the table of `tail` in its Full form: one read of
    /// `[filter_first, footer)` (the root again included, so the region is
    /// one buffer, as `open` reads it), every page verified (`check_filter`,
    /// `load_index`), level 0 and the fence built. Returns the table and the
    /// bytes the region read moved.
    pub(crate) fn full_of(
        tail: Tail,
        file: Arc<dyn ReadableFile>,
        kernels: &'static Kernels,
    ) -> Result<(Table2, u64)> {
        let Tail {
            footer,
            seed,
            cutoffs,
            root,
            range_dels,
        } = tail;
        drop(root);
        Self::full_from(footer, seed, cutoffs, file, kernels, range_dels)
    }

    /// [`Table2::full_of`] from the footer's parts. Slice 049a: `keep` is
    /// the range-tombstone list a shell already decoded (a promotion keeps
    /// it); `None` decodes the section from the region.
    fn full_from(
        footer: Footer,
        seed: u64,
        cutoffs: Cutoffs,
        file: Arc<dyn ReadableFile>,
        kernels: &'static Kernels,
        keep: Option<Arc<FragList>>,
    ) -> Result<(Table2, u64)> {
        let k = kernels;
        // The footer follows the index (`index_root + 1` when there is
        // one; slice 049a: the section's end on an entry-free table).
        let footer_no = footer
            .index_first
            .checked_add(footer.index_pages)
            .ok_or_else(|| corrupt("footer: the index past 2^32"))?;
        let n = footer_no
            .checked_sub(footer.filter_first)
            .ok_or_else(|| corrupt("footer: filter_first past the footer"))?;
        let bytes = n as usize * PAGE_SIZE;
        let meta = file.read_block(
            u64::from(footer.filter_first) * PAGE_SIZE as u64,
            bytes,
            None,
        )?;
        let (mp, rest) = meta.as_chunks::<PAGE_SIZE>();
        if mp.len() != n as usize || !rest.is_empty() {
            return Err(corrupt("short read of the filter and index"));
        }
        let range_dels = match keep {
            Some(l) if footer.rd.is_some() => Some(l),
            _ => section_of_region(&footer, mp, seed, k)?,
        };
        let (level0, fence) = index_of_region(&footer, mp, seed, k)
            .map_err(|e| in_table(e, &*file, footer.object_id))?;
        Ok((
            Table2 {
                footer,
                seed,
                cutoffs,
                file,
                kernels,
                meta,
                level0,
                fence: Fence::Full(fence),
                range_dels,
                ilv_get_pages: DEFAULT_ILV_GET_PAGES,
            },
            bytes as u64,
        ))
    }

    /// Slice 050 (F2): this shell's Full form, as [`Table2::full_of`] (one
    /// region read, every page verified). `Corruption` on a Full table.
    pub(crate) fn promoted(&self) -> Result<(Table2, u64)> {
        if self.shell().is_none() {
            return Err(corrupt("promoting a table that is not a shell"));
        }
        let (mut full, bytes) = Self::full_from(
            self.footer.clone(),
            self.seed,
            self.cutoffs,
            Arc::clone(&self.file),
            self.kernels,
            self.range_dels.clone(),
        )?;
        full.ilv_get_pages = self.ilv_get_pages;
        Ok((full, bytes))
    }

    /// Slice 050 (F3): this Full table as a shell, built from its resident
    /// pages with no I/O: its root page copied into a frame of its own and
    /// verified again. `Corruption` on a shell.
    /// `wanted` is the Full charge the table had.
    pub(crate) fn demoted(&self, stats: Arc<MetaPageStats>, wanted: u64) -> Result<Table2> {
        if self.shell().is_some() {
            return Err(corrupt("demoting a shell"));
        }
        let rd = self.range_dels.clone();
        if self.footer.entries == 0 {
            // Slice 049a: an entry-free table's shell is its footer and
            // its list.
            let tail = Tail {
                footer: self.footer.clone(),
                seed: self.seed,
                cutoffs: self.cutoffs,
                root: None,
                range_dels: rd,
            };
            let mut shell =
                Self::shell_of(tail, Arc::clone(&self.file), self.kernels, stats, wanted)?;
            shell.ilv_get_pages = self.ilv_get_pages;
            return Ok(shell);
        }
        let at = self
            .footer
            .index_root
            .checked_sub(self.footer.filter_first)
            .ok_or_else(|| corrupt("footer: the root before filter_first"))?;
        let page = self
            .meta_pages()
            .get(at as usize)
            .ok_or_else(|| corrupt("the index root is not resident"))?;
        let meta = verify_root(&self.footer, self.seed, self.kernels, page)?;
        let tail = Tail {
            footer: self.footer.clone(),
            seed: self.seed,
            cutoffs: self.cutoffs,
            root: Some(CachedPage::filled(Some(meta), page)),
            range_dels: rd,
        };
        let mut shell = Self::shell_of(tail, Arc::clone(&self.file), self.kernels, stats, wanted)?;
        shell.ilv_get_pages = self.ilv_get_pages;
        Ok(shell)
    }

    /// Slice 050 (B, C): [`Table2::point`] on a shell: the filter page the
    /// hash probes (C), the descent from the root (B2, B3), then the key
    /// pages as the Full walk visits them, with each `CONT_NEXT` successor
    /// found sideways (B4).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn shell_point<C: Table2Cache + ?Sized>(
        &self,
        sh: &Shell,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
        out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        hash: Option<u64>,
        up: Option<&mut (dyn Unpack + '_)>,
    ) -> Result<Option<Found>> {
        if planted(Canary::ShellReloadsRegion) {
            // The canary: the shell reads its whole region for the get.
            let (full, _) = Self::full_from(
                self.footer.clone(),
                self.seed,
                self.cutoffs,
                Arc::clone(&self.file),
                self.kernels,
                self.range_dels.clone(),
            )?;
            return full.point(key, snapshot, cache, out, gap, hash, up);
        }
        let h = hash.unwrap_or_else(|| key_hash(key));
        let mut sc = ReadScratch::new();
        if !self.shell_may_contain(sh, h, cache, &mut sc)? {
            return Ok(None);
        }
        let mut fresh = Fresh::new();
        let r = self.shell_walk(
            sh,
            key,
            snapshot,
            cache,
            out,
            gap,
            tag(h),
            &mut sc,
            &mut fresh,
            up,
        );
        match r {
            Ok(_) => fresh.admit(cache, self.footer.object_id),
            Err(_) => fresh.discard(),
        }
        r
    }

    /// The walk of [`Table2::shell_point`] past the filter.
    #[allow(clippy::too_many_arguments)]
    fn shell_walk<C: Table2Cache + ?Sized>(
        &self,
        sh: &Shell,
        key: &[u8],
        snapshot: Seq,
        cache: &mut C,
        mut out: Option<&mut Vec<u8>>,
        gap: Option<u8>,
        t: u8,
        sc: &mut ReadScratch,
        fresh: &mut Fresh,
        mut up: Option<&mut (dyn Unpack + '_)>,
    ) -> Result<Option<Found>> {
        let Some(mut cur) = self.shell_descend(sh, key, Some(snapshot), cache, sc, fresh)? else {
            return Ok(None);
        };
        let mut expect: Option<u64> = None;
        let r = loop {
            let step = {
                // The level 0 entry, read in place: its key page and its
                // separator (R1: no copy).
                let v = match cur.page.page().view(self.kernels) {
                    Some(v) => v,
                    None => break Err(corrupt("an index page with no layout")),
                };
                let g = match self.shell_loc(&v, &cur) {
                    Ok(g) => g,
                    Err(e) => break Err(e),
                };
                if expect.is_some_and(|e| e != u64::from(g.page)) {
                    break Err(corrupt(format!(
                        "key page at {}: not at p + 1 + run_pages of the page before",
                        g.page
                    )));
                }
                let sep = self.sep_at(&v, cur.i, &g);
                // IL5 (§I.3.1): a shell holds no get map; its value reads
                // fall back from the walk back on the held level 0 page.
                let ilv = if gap.is_some() && self.is_ilv() {
                    IlvGet {
                        tag: Some(t),
                        walk: shell_walk_carried(v.vheap(), cur.i, cur.at),
                    }
                } else {
                    IlvGet::default()
                };
                self.visit(
                    &g,
                    cache,
                    out.as_deref_mut(),
                    gap,
                    sc,
                    Some(&sep),
                    ilv,
                    up.as_deref_mut(),
                    |kv| Ok(self.step_for(kv, &g, key, Some(t), snapshot)),
                )
            };
            match step {
                Ok(Step::Found(f)) => break Ok(Some(f)),
                Ok(Step::Absent) => break Ok(None),
                Ok(Step::Next(p)) => expect = Some(p),
                Err(e) => break Err(e),
            }
            match self.shell_advance(sh, &mut cur, cache, sc, fresh) {
                Ok(true) => {}
                Ok(false) => break Ok(None),
                Err(e) => break Err(e),
            }
        };
        cur.page.release();
        r
    }

    /// The place of key page `g` in the group region: the first key page
    /// starts it, the last ends it.
    #[inline]
    fn sep_place(&self, g: &GroupLoc) -> (bool, bool) {
        (
            g.page == 0,
            u64::from(g.page) + 1 + u64::from(g.run) == u64::from(self.footer.group_pages),
        )
    }

    /// The level 0 entry `sep` (a key page's separator, copied by a scan)
    /// of key page `g`, with its place.
    #[inline]
    fn sep_of<'e>(&self, sep: &'e PageEntry, g: &GroupLoc) -> Sep<'e> {
        let (first, last) = self.sep_place(g);
        Sep {
            key: KeyRef::whole(&sep.key),
            seq: sep.seq,
            first,
            last,
        }
    }

    /// Entry `i` of level 0 page `v` as key page `g`'s separator, in place,
    /// with its place.
    #[inline]
    fn sep_at<'e>(&self, v: &KeyPageView<'e>, i: usize, g: &GroupLoc) -> Sep<'e> {
        let (first, last) = self.sep_place(g);
        Sep {
            key: v.key_ref(i),
            seq: v.seq_at(i),
            first,
            last,
        }
    }

    /// The key page `cur` names, from its level 0 entry (`v`, the view of
    /// `cur`'s page): page, `run` and `front` (no ordinal:
    /// [`SHELL_ORDINAL`]).
    #[inline]
    fn shell_loc(&self, v: &KeyPageView<'_>, cur: &L0At<'_>) -> Result<GroupLoc> {
        let vh = v.vheap();
        match (vh.get(2 * cur.i), vh.get(2 * cur.i + 1)) {
            (Some(&run), Some(&front)) => Ok(GroupLoc {
                ordinal: SHELL_ORDINAL,
                page: cur.at,
                run,
                front,
            }),
            _ => Err(corrupt("a level 0 entry past its page")),
        }
    }

    /// **B2, B3: the descent on a shell.** From the root, at each index page
    /// the entry the search picks names the child: `seek_internal(key,
    /// snapshot)` for a point read (the first separator at or after `(key,
    /// snapshot)` in internal order), `seek(key)` for a scan's seek (the
    /// first whose user key is at least `key`). Each page below the root
    /// comes through `cache` ([`Table2::index_page`]) and is checked against
    /// the path: its last entry is its parent's separator, in key and seq
    /// (rule 1), and its first entry follows the separator before (the
    /// parent's entry `i − 1`, or the bound carried down) by `order_across`,
    /// with `CONT_PREV` clear when there is none (rule 2). At level 0 the
    /// key page is at `aux + i + Σ run[t < i]` (rule 3; `check_children`
    /// bounded it inside `group_pages`). `None` when the target is past the
    /// root's last entry. At most `index_levels − 1` page fetches; never a
    /// loop.
    ///
    /// Fix round (R1): the separators are compared in place. The walk
    /// holds the parent page (and the page of the bound, when it is
    /// further up) instead of copying their entries, and borrows the root.
    fn shell_descend<'s, C: Table2Cache + ?Sized>(
        &self,
        sh: &'s Shell,
        key: &[u8],
        snapshot: Option<Seq>,
        cache: &mut C,
        sc: &mut ReadScratch,
        fresh: &mut Fresh,
    ) -> Result<Option<L0At<'s>>> {
        let k = self.kernels;
        // Slice 049a: an entry-free table has no index: no entry is `>=`
        // any key.
        let Some(root) = sh.root.as_ref() else {
            return Ok(None);
        };
        let mut level = self
            .footer
            .index_levels
            .checked_sub(1)
            .ok_or_else(|| corrupt("footer: no index levels"))?;
        let mut page = Held::Root(root);
        // The parent page and its chosen entry: the separator of `page`.
        let mut parent: Option<(Held<'s>, usize)> = None;
        let mut bound = Bound::None;
        let r = loop {
            let picked = self.descend_step(&page, parent.as_ref(), &bound, key, snapshot, level);
            let (i, child) = match picked {
                Ok(Some(ic)) => ic,
                Ok(None) => break Ok(None),
                Err(e) => break Err(e),
            };
            if level == 0 {
                break Ok(Some(i));
            }
            let child = match u32::try_from(child) {
                Ok(c) => c,
                Err(_) => break Err(corrupt("a child past 2^32 pages")),
            };
            level -= 1;
            let next = match self.index_page(sh, child, level, cache, sc, fresh) {
                Ok(n) => n,
                Err(e) => break Err(e),
            };
            // `page` becomes the parent; the bound moves down: entry
            // `i − 1` of the new parent, or the one carried (which leaves
            // the old parent with it when it was there).
            let old = parent.replace((std::mem::replace(&mut page, Held::Page(next)), i));
            let carried = std::mem::replace(&mut bound, Bound::None);
            bound = if i > 0 {
                carried.release();
                if let Some((o, _)) = old {
                    o.release();
                }
                Bound::InParent(i - 1)
            } else {
                match (carried, old) {
                    (Bound::InParent(b), Some((o, _))) => Bound::Above(o, b),
                    (c, o) => {
                        if let Some((o, _)) = o {
                            o.release();
                        }
                        c
                    }
                }
            };
        };
        if let Some((p, _)) = parent {
            p.release();
        }
        bound.release();
        match r {
            Ok(Some(i)) => {
                // Level 0: the child is the key page of entry `i`.
                let at = {
                    let v = page
                        .page()
                        .view(k)
                        .ok_or_else(|| corrupt("an index page with no layout"));
                    v.and_then(|v| {
                        let c = u64::from(v.aux()) + i as u64 + sum_runs(v.vheap(), i);
                        u32::try_from(c).map_err(|_| corrupt("a child past 2^32 pages"))
                    })
                };
                match at {
                    Ok(at) => Ok(Some(L0At { page, i, at })),
                    Err(e) => {
                        page.release();
                        Err(e)
                    }
                }
            }
            Ok(None) => {
                page.release();
                Ok(None)
            }
            Err(e) => {
                page.release();
                Err(e)
            }
        }
    }

    /// One level of [`Table2::shell_descend`]: index page `page` (at
    /// `level`) checked against its path (B3 rules 1 and 2, when it has a
    /// parent), and the entry its search picks with the child's logical
    /// page (`aux + i`, below level 0; at level 0 the caller adds the runs).
    /// `None` past the page's last entry.
    #[inline]
    fn descend_step(
        &self,
        page: &Held<'_>,
        parent: Option<&(Held<'_>, usize)>,
        bound: &Bound<'_>,
        key: &[u8],
        snapshot: Option<Seq>,
        level: u8,
    ) -> Result<Option<(usize, u64)>> {
        let k = self.kernels;
        let no_layout = || corrupt("an index page with no layout");
        let v = page.page().view(k).ok_or_else(no_layout)?;
        let n = v.len();
        let Some(last) = n.checked_sub(1) else {
            return Err(corrupt(format!("index page {}: no entries", v.page_no())));
        };
        if let Some((pp, pi)) = parent {
            let pv = pp.page().view(k).ok_or_else(no_layout)?;
            let pi = *pi;
            if pi >= pv.len() {
                return Err(corrupt("a separator past its index page"));
            }
            if !planted(Canary::DescentSkipsSeparator)
                && !(v.seq_at(last) == pv.seq_at(pi) && v.key_ref(last).eq_with(&pv.key_ref(pi), k))
            {
                return Err(corrupt(format!(
                    "index page {}: its last entry is not its parent's separator",
                    v.page_no()
                )));
            }
            if !planted(Canary::DescentSkipsLowerBound) {
                let follows = |bv: &KeyPageView<'_>, b: usize| {
                    b < bv.len()
                        && order_across(
                            v.key_ref(0).cmp_with(&bv.key_ref(b), k),
                            bv.seq_at(b),
                            v.seq_at(0),
                            v.cont_prev(),
                        )
                };
                let ok = match bound {
                    Bound::None => !v.cont_prev(),
                    Bound::InParent(b) => follows(&pv, *b),
                    Bound::Above(h, b) => follows(&h.page().view(k).ok_or_else(no_layout)?, *b),
                };
                if !ok {
                    return Err(corrupt(format!(
                        "index page {}: its first entry does not follow the separator \
                         before its parent's",
                        v.page_no()
                    )));
                }
            }
        }
        let i = match snapshot {
            Some(s) => v.seek_internal(key, s),
            None => v.seek(key),
        };
        if i >= n {
            return Ok(None);
        }
        let child = if level == 0 {
            0
        } else {
            u64::from(v.aux()) + i as u64
        };
        Ok(Some((i, child)))
    }

    /// **B4: the next key page** after `cur`'s: entry `i + 1` of the same
    /// level 0 page, or else entry 0 of the next level 0 page (the logical
    /// page after it), read through `cache` and verified at level 0, whose
    /// first entry must follow `cur`'s entry (its separator, compared in
    /// place) by
    /// `order_across` (with `CONT_PREV` equal to the page before's
    /// `CONT_NEXT`), and whose `aux` must be where the page before ended.
    /// `false` at the table's last key page (level 0 ends at
    /// `group_pages`).
    fn shell_advance<'s, C: Table2Cache + ?Sized>(
        &self,
        sh: &'s Shell,
        cur: &mut L0At<'s>,
        cache: &mut C,
        sc: &mut ReadScratch,
        fresh: &mut Fresh,
    ) -> Result<bool> {
        let k = self.kernels;
        let (end, cont_next, no) = {
            let v = cur
                .page
                .page()
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            let run = *v
                .vheap()
                .get(2 * cur.i)
                .ok_or_else(|| corrupt("a level 0 entry past its page"))?;
            let end = u64::from(cur.at) + 1 + u64::from(run);
            if cur.i + 1 < v.len() {
                cur.i += 1;
                cur.at = u32::try_from(end).map_err(|_| corrupt("a key page past 2^32"))?;
                return Ok(true);
            }
            (end, v.cont_next(), v.page_no())
        };
        if end >= u64::from(self.footer.group_pages) {
            return Ok(false);
        }
        let no = no
            .checked_add(1)
            .ok_or_else(|| corrupt("an index page at 2^32"))?;
        let next = self.index_page(sh, no, 0, cache, sc, fresh)?;
        {
            let v = cur
                .page
                .page()
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            let nv = next
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            if !planted(Canary::SuccessorSkipsOrder)
                && (cont_next != nv.cont_prev()
                    || !order_across(
                        nv.key_ref(0).cmp_with(&v.key_ref(cur.i), k),
                        v.seq_at(cur.i),
                        nv.seq_at(0),
                        nv.cont_prev(),
                    ))
            {
                return Err(corrupt(format!(
                    "index level 0 page {no}: out of order with the page before"
                )));
            }
            if u64::from(nv.aux()) != end {
                return Err(corrupt(format!(
                    "index level 0 page {no}: aux is not where the page before ended"
                )));
            }
        }
        std::mem::replace(&mut cur.page, Held::Page(next)).release();
        cur.i = 0;
        cur.at = u32::try_from(end).map_err(|_| corrupt("a key page past 2^32"))?;
        Ok(true)
    }

    /// Index page `no` of this shell, expected at `level` (B2): a cache hit
    /// (class `Index`) attaches the layout it was admitted with; a miss
    /// reads the one page into a frame (the thread's spare, else a new
    /// one), verifies it ([`verify_index_page`]) and holds it in `fresh`,
    /// admitted `Meta` once the walk succeeds. A page that fails is never
    /// admitted.
    fn index_page<C: Table2Cache + ?Sized>(
        &self,
        sh: &Shell,
        no: u32,
        level: u8,
        cache: &mut C,
        sc: &mut ReadScratch,
        fresh: &mut Fresh,
    ) -> Result<Arc<CachedPage>> {
        let id = self.footer.object_id;
        if let Some(p) = cache.get_meta(id, no, MetaClass::Index) {
            if p.meta.is_none() {
                return Err(corrupt(
                    "the cache returned a page with no layout for an index page",
                ));
            }
            sh.stats.hits.fetch_add(1, AtomicOrdering::Relaxed);
            return Ok(p);
        }
        let mut f = sc.read_frame(&*self.file, no, cache.frames())?;
        let meta =
            match verify_index_page(&self.footer, self.seed, self.kernels, f.bytes(), no, level) {
                Ok(m) => m,
                Err(e) => {
                    recycle(f);
                    return Err(in_table(e, &*self.file, id));
                }
            };
        sc.before_admit(&mut f);
        Arc::make_mut(&mut f).meta = Some(meta);
        sh.stats.reads.fetch_add(1, AtomicOrdering::Relaxed);
        fresh.push(cache, id, no, &f);
        Ok(f)
    }

    /// **C: the paged filter probe.** For each plane the footer names, plane
    /// 0 first, the filter page that holds `hash`'s block, through `cache`
    /// (class `Filter`): a miss reads the page, runs [`check_filter_page`]
    /// on it and admits it `Meta`. A missing page is never taken as
    /// "absent". `false` only if a plane rules the key out.
    fn shell_may_contain<C: Table2Cache + ?Sized>(
        &self,
        sh: &Shell,
        hash: u64,
        cache: &mut C,
        sc: &mut ReadScratch,
    ) -> Result<bool> {
        let f = &self.footer;
        let id = f.object_id;
        let planes = u32::from(f.filter_planes);
        let words = 8 / planes as usize;
        let per = FILTER_SLOTS_PER_PLANE * planes;
        let blk = block_of(hash, f.filter_blocks);
        let (q, s) = (blk / per, (blk % per) as usize);
        if q >= f.filter_pages_per_plane {
            return Err(corrupt("a filter block past the filter pages"));
        }
        let m = masks(hash);
        for p in 0..planes {
            let no = f.filter_first + p * f.filter_pages_per_plane + q;
            let page = match cache.get_meta(id, no, MetaClass::Filter) {
                Some(pg) => {
                    if pg.meta.is_some() {
                        return Err(corrupt(
                            "the cache returned a key or index page for a filter page",
                        ));
                    }
                    sh.stats.hits.fetch_add(1, AtomicOrdering::Relaxed);
                    pg
                }
                None => {
                    if planted(Canary::FilterMissIsAbsent) {
                        return Ok(false);
                    }
                    let mut pg = sc.read_frame(&*self.file, no, cache.frames())?;
                    if let Err(e) = check_filter_page(f, pg.bytes(), p, q, self.seed, self.kernels)
                    {
                        recycle(pg);
                        return Err(e);
                    }
                    sc.before_admit(&mut pg);
                    sh.stats.reads.fetch_add(1, AtomicOrdering::Relaxed);
                    if let Some(old) = cache.insert_meta(
                        id,
                        no,
                        MetaClass::Filter,
                        Arc::clone(&pg),
                        meta_priority(),
                    ) {
                        recycle_into(old, cache.frames());
                    }
                    pg
                }
            };
            let at = G_SLOTS_AT + 4 * words * s;
            let hit =
                (0..words).all(|w| le32(page.bytes(), at + 4 * w) & m[p as usize * words + w] != 0);
            recycle(page);
            if !hit {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Slice 049a (decision 1): the range-tombstone section's first page,
/// `index_first − ilv_map_pages − rd_pages` (`filter_first + planes ×
/// ppp`, which `parse_footer` tiled; IL2: the get map follows the
/// section); 0 pages when the flag is clear.
fn rd_first(f: &Footer) -> Result<u32> {
    let pages = f.rd.as_ref().map_or(0, |rd| rd.pages);
    // IL2: the get map lies between the section and the index.
    f.index_first
        .checked_sub(f.ilv_map_pages)
        .and_then(|m| m.checked_sub(pages))
        .ok_or_else(|| corrupt("footer: the section before page 0"))
}

/// Slice 049a: the range-tombstone section of a region read `mp` (pages
/// `[filter_first, footer)`), verified and decoded; `None` when the flag
/// is clear.
fn section_of_region(
    f: &Footer,
    mp: &[PageBuf],
    seed: u64,
    k: &Kernels,
) -> Result<Option<Arc<FragList>>> {
    let Some(rd) = &f.rd else {
        return Ok(None);
    };
    let first = rd_first(f)?;
    let at = first
        .checked_sub(f.filter_first)
        .ok_or_else(|| corrupt("footer: the section before filter_first"))? as usize;
    let pages = mp
        .get(at..at + rd.pages as usize)
        .ok_or_else(|| corrupt("range tombstones: the section past the read"))?;
    decode_section(f, rd, pages, first, seed, k).map(|l| Some(Arc::new(l)))
}

/// The filter, verified, and index level 0 with its fence, from a region
/// read `mp`. Slice 049a: an entry-free table has neither (empty). IL2: an
/// ILV table's get map, checked (M1-M6), and level 0's offsets column; a
/// map page that fails fails the load (Q37), and so a shell's promotion.
fn index_of_region(
    f: &Footer,
    mp: &[PageBuf],
    seed: u64,
    k: &'static Kernels,
) -> Result<(Level0, FenceIndex)> {
    if f.entries == 0 {
        return Ok((Level0::default(), FenceIndex::default()));
    }
    check_filter(f, mp, seed, k)?;
    let mut level0 = load_index(f, mp, seed, k)?;
    // IL2 (§I.2.4, Q37): an ILV table's get map, M1-M6, and level 0's
    // offsets column. One branch; a runs table does no more.
    if f.ilv_map_pages > 0 {
        level0.ilv_offsets = ilv_map_of_region(f, mp, seed, &level0, k)?;
    }
    let fence = FenceIndex::build(&level0);
    Ok((level0, fence))
}

/// Verifies every `GF2` page of the footer's planes (design 03 §1.6 "`GF2`
/// filter page"): its trailer, layout, hash, `planes`, `plane`, `n_blocks`,
/// `first_block = q × S`, `slots = min(S, n_blocks − first_block)`, and
/// zeros in the reserved bytes, the unused slots and up to `0xFE8`.
fn check_filter(f: &Footer, mp: &[PageBuf], seed: u64, k: &Kernels) -> Result<()> {
    let planes = u32::from(f.filter_planes);
    for p in 0..planes {
        for q in 0..f.filter_pages_per_plane {
            let idx = p * f.filter_pages_per_plane + q;
            let b = mp
                .get(idx as usize)
                .ok_or_else(|| corrupt("a filter page past the read"))?;
            check_filter_page(f, b, p, q, seed, k)?;
        }
    }
    Ok(())
}

/// Order of `(a, aseq)` against the next entry `(b, bseq)` across two pages
/// of one sequence (key pages, or index pages of one level), given the
/// later page's `CONT_PREV`: `b` after `a` in internal order, with `CONT_PREV`
/// set exactly when the user keys are equal.
fn order_across(cmp_b_to_a: Ordering, aseq: Seq, bseq: Seq, cont_prev: bool) -> bool {
    match cmp_b_to_a {
        Ordering::Greater => !cont_prev,
        Ordering::Equal => cont_prev && bseq < aseq,
        Ordering::Less => false,
    }
}

/// `CONT_PREV`/`CONT_NEXT` and internal order across the pages of one
/// index level; the first page has `CONT_PREV` clear, the last `CONT_NEXT`.
fn check_level_links(views: &[KeyPageView<'_>], scratch: &mut PageEntry) -> Result<()> {
    let (Some(first), Some(last)) = (views.first(), views.last()) else {
        return Err(corrupt("an index level with no pages"));
    };
    if first.cont_prev() || last.cont_next() {
        return Err(corrupt(format!(
            "index pages {}..{}: CONT_PREV on a level's first page or CONT_NEXT on its last",
            first.page_no(),
            last.page_no()
        )));
    }
    for w in views.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.cont_next() != b.cont_prev() {
            return Err(corrupt(format!(
                "index page {}: CONT_PREV disagrees with the previous page's CONT_NEXT",
                b.page_no()
            )));
        }
        a.entry_into(a.len() - 1, scratch);
        if !order_across(
            b.cmp_key(0, &scratch.key),
            scratch.seq,
            b.seq_at(0),
            b.cont_prev(),
        ) {
            return Err(corrupt(format!(
                "index page {}: out of order with the page before",
                b.page_no()
            )));
        }
    }
    Ok(())
}

/// Verifies the index pages `lo..hi` (logical pages; `mp` starts at
/// logical page `base`: `filter_first` for a region read) as pages of
/// `level`.
#[allow(clippy::too_many_arguments)]
fn parse_index_pages<'a>(
    f: &Footer,
    mp: &'a [PageBuf],
    base: u32,
    seed: u64,
    k: &'static Kernels,
    lo: u64,
    hi: u64,
    level: u8,
) -> Result<Vec<KeyPageView<'a>>> {
    let filter_first = u64::from(base);
    (lo..hi)
        .map(|no| {
            let b = no
                .checked_sub(filter_first)
                .and_then(|r| mp.get(r as usize))
                .ok_or_else(|| corrupt(format!("index page {no} outside the index region")))?;
            // `no` is below the footer page, so it fits a u32.
            KeyPageView::parse_index(b, no as u32, level, f.object_id, seed, k)
        })
        .collect()
}

/// Verifies index level 0's pages `lo..hi` and fills `l0`'s key, seq,
/// `run` and `front` columns from the verification pass: each key as K4
/// stitches it (by K13), each `[run, front]` from the value heap (every
/// level 0 value is exactly those 2 bytes). `pages` is filled by the
/// caller's tiling pass. `mp` starts at logical page `base`.
#[allow(clippy::too_many_arguments)]
fn parse_level0_pages<'a>(
    f: &Footer,
    mp: &'a [PageBuf],
    base: u32,
    seed: u64,
    k: &'static Kernels,
    lo: u64,
    hi: u64,
    l0: &mut Level0,
) -> Result<Vec<KeyPageView<'a>>> {
    let filter_first = u64::from(base);
    let mut views = Vec::with_capacity(hi.saturating_sub(lo) as usize);
    for no in lo..hi {
        let b = no
            .checked_sub(filter_first)
            .and_then(|r| mp.get(r as usize))
            .ok_or_else(|| corrupt(format!("index page {no} outside the index region")))?;
        let mut collect = KeyCollect {
            bytes: &mut l0.keys,
            ends: &mut l0.ends,
        };
        // `no` is below the footer page, so it fits a u32.
        let v =
            KeyPageView::parse_index_collect(b, no as u32, 0, f.object_id, seed, k, &mut collect)?;
        let n = v.len();
        let vh = v.vheap();
        if vh.len() != 2 * n {
            return Err(corrupt(format!(
                "index page {no}: a level 0 value that is not 2 bytes"
            )));
        }
        l0.seqs.extend((0..n).map(|i| v.seq_at(i)));
        l0.runs.extend(vh.iter().step_by(2));
        l0.fronts.extend(vh.iter().skip(1).step_by(2));
        views.push(v);
    }
    Ok(views)
}

/// Verifies the whole index tree, top down (see the module's "Choices"),
/// and returns index level 0, built from the verification of its pages.
fn load_index(f: &Footer, mp: &[PageBuf], seed: u64, k: &'static Kernels) -> Result<Level0> {
    load_index_at(f, mp, f.filter_first, seed, k)
}

/// [`load_index`] over pages `mp` that start at logical page `base`
/// (slice 059: `Db::verify` reads the section and index without the
/// filter before them).
fn load_index_at(
    f: &Footer,
    mp: &[PageBuf],
    base: u32,
    seed: u64,
    k: &'static Kernels,
) -> Result<Level0> {
    let index_first = u64::from(f.index_first);
    let kp = f.key_pages as usize;
    let mut l0 = Level0::default();
    l0.ends.reserve(kp);
    l0.seqs.reserve(kp);
    l0.pages.reserve(kp);
    l0.runs.reserve(kp);
    l0.fronts.reserve(kp);
    let parse_level = |lo: u64, hi: u64, level: u8, l0: &mut Level0| {
        if level == 0 {
            parse_level0_pages(f, mp, base, seed, k, lo, hi, l0)
        } else {
            parse_index_pages(f, mp, base, seed, k, lo, hi, level)
        }
    };
    let mut scratch = PageEntry {
        key: Vec::with_capacity(MAX_KEY_LEN),
        seq: 0,
        kind: ValueKind::Inline,
        same_key: false,
        value: ValueLoc::None,
    };
    // The root's level, then down.
    let mut level = f.index_levels - 1;
    let mut lo = u64::from(f.index_root);
    let mut cur = parse_level(lo, lo + 1, level, &mut l0)?;
    while level > 0 {
        check_level_links(&cur, &mut scratch)?;
        let total: u64 = cur.iter().map(|v| v.len() as u64).sum();
        let child_lo = lo
            .checked_sub(total)
            .filter(|&c| c >= index_first)
            .ok_or_else(|| corrupt(format!("index level {level}: its children leave the index")))?;
        let children = parse_level(child_lo, lo, level - 1, &mut l0)?;
        let mut next = child_lo;
        for v in &cur {
            if u64::from(v.aux()) != next {
                return Err(corrupt(format!(
                    "index page {}: aux does not tile level {}",
                    v.page_no(),
                    level - 1
                )));
            }
            for i in 0..v.len() {
                let c = children
                    .get((next - child_lo) as usize + i)
                    .ok_or_else(|| corrupt("an index separator without a child"))?;
                v.entry_into(i, &mut scratch);
                if !c.entry_is(c.len() - 1, &scratch.key, scratch.seq) {
                    return Err(corrupt(format!(
                        "index page {}: separator {i} is not its child's last entry",
                        v.page_no()
                    )));
                }
            }
            next += v.len() as u64;
        }
        cur = children;
        lo = child_lo;
        level -= 1;
    }
    if lo != index_first {
        return Err(corrupt("index level 0 does not start at index_first"));
    }
    check_level_links(&cur, &mut scratch)?;

    // Level 0 tiles the group region: each entry's page is the running sum.
    let n = l0.len();
    if n != kp || l0.seqs.len() != n || l0.runs.len() != n || l0.fronts.len() != n {
        return Err(corrupt("index level 0 does not hold key_pages entries"));
    }
    let mut pos = 0u64;
    let mut e = 0usize;
    let group_pages = u64::from(f.group_pages);
    for v in &cur {
        if u64::from(v.aux()) != pos {
            return Err(corrupt(format!(
                "index page {}: aux does not tile the group region",
                v.page_no()
            )));
        }
        for run in l0.runs.get(e..e + v.len()).unwrap_or_default() {
            if pos >= group_pages {
                return Err(corrupt("index level 0 passes group_pages"));
            }
            // Below group_pages, so it fits a u32.
            l0.pages.push(pos as u32);
            pos += 1 + u64::from(*run);
        }
        e += v.len();
    }
    if pos != group_pages || l0.pages.len() != n {
        return Err(corrupt(
            "index level 0 does not end at group_pages with key_pages entries",
        ));
    }
    if l0.key(n - 1) != f.largest.as_slice() {
        return Err(corrupt("footer: largest is not index level 0's last key"));
    }
    // Slice 047 (V): nothing recorded yet; a table opened again starts
    // unrecorded.
    l0.verified = (0..n).map(|_| AtomicU64::new(0)).collect();
    Ok(l0)
}

/// The most pages an iterator reads per `read_block` on a miss: 64 (256
/// KiB), or one whole group when a group is longer. A `Direct` iterator
/// ([`Table2::iter`], compaction's inputs) reads this much from its first
/// read; an adaptive one (a user scan) grows to it (slice 041).
pub const READAHEAD_PAGES: u64 = 64;

/// An iterator's read-ahead state that a scan hands from one table's
/// iterator to the next (slice 041): the buffer, reused as the next read's
/// spare so a scan across a level allocates its buffers once, the next
/// read's size in groups (`None`: the iterator's own start, one group or
/// its hint), how many entries the source has yielded so far (for a
/// hinted scan's cap, ruling R1), and whether its hint is spent (ruling
/// L4).
#[derive(Debug, Default)]
pub(crate) struct ReadAhead {
    buf: Option<BlockBuf>,
    groups: Option<u64>,
    yielded: u64,
    spent: bool,
}

/// Ruling R1 of slice 041: the groups a hinted scan's read holds at most
/// when it still asks for `left` entries of a table of `entries` entries
/// in `key_pages` groups: `ceil(left * key_pages / entries) + 1` (the
/// groups `left` entries span at the table's mean, plus one for where the
/// scan starts in its first group), exact in `u128` and saturating;
/// `u64::MAX` (no estimate) for a footer that counts no entries.
pub(crate) fn hint_groups(entries: u64, key_pages: u32, left: u64) -> u64 {
    if entries == 0 {
        return u64::MAX;
    }
    let need = (u128::from(left) * u128::from(key_pages)).div_ceil(u128::from(entries));
    u64::try_from(need + 1).unwrap_or(u64::MAX)
}

/// A lending iterator over a table's entries, in internal order. Each
/// entry is decoded with `KeyPageView::entry_into` into buffers the
/// iterator keeps, so it allocates nothing per entry. It checks the rules
/// between key pages (`CONT_PREV`/`CONT_NEXT`, order across the boundary).
///
/// - **Without a cache** ([`Table2::iter`]): groups are read ahead, up to
///   [`READAHEAD_PAGES`] pages per `read_block` into one reused buffer, and
///   each group is verified when the iterator reaches it (its key page by
///   K1 and K4 and against its level 0 entry, every run page against
///   `rhash`).
/// - **Through a cache** ([`Table2::iter_cached`]): each group's pages come
///   from the cache (no check on a hit, beyond the page's class); on a
///   miss the group is taken from the read-ahead buffer if it holds it,
///   else read ahead as below; then it alone is verified and its pages
///   inserted. Groups read ahead but not reached are neither verified nor
///   cached (slice 041), and a failing group's error comes when the scan
///   reaches it.
/// - **Read sizes (slice 041).** Through a cache (and a user scan of a
///   store with no cache, [`Table2Iter::adaptive`]) the reads are
///   adaptive, as RocksDB's auto read-ahead: the first miss reads one
///   group, the one needed; each later miss reads twice as many groups as
///   the read before, up to [`READAHEAD_PAGES`] pages; a seek to a group
///   outside the buffer's span starts again at one group, a seek inside
///   it reads nothing and keeps the size. A read is whole groups, at
///   least one (a group longer than the size is read whole). An engine
///   scan's iterator ([`Table2Iter::hinted`], ruling R1) starts (and
///   starts again after a seek) at the groups its limit spans instead of
///   one, and every read holds at most the groups the entries it still
///   asks for span ([`hint_groups`]). A `Direct`
///   iterator ([`Table2::iter`], compaction's inputs) reads up to
///   [`READAHEAD_PAGES`] pages from the first read.
///
/// The iterator borrows its table and cache (`T = &Table2`, `M = &mut C`:
/// [`Table2::iter`], [`Table2::iter_cached`]), or owns them
/// ([`Table2::owning_iter`], slice 040 review M1): a merge that reads a
/// level one table at a time then holds only the table it reads, not
/// every table it passed. `T` is anything that lends the table (an
/// `Arc<Table2>`, or an owner's handle); `M` anything that lends the
/// cache.
pub struct Table2Iter<
    't,
    C: Table2Cache + ?Sized = PageCache,
    T: Borrow<Table2> = &'t Table2,
    M: BorrowMut<C> = &'t mut C,
> {
    table: T,
    cache: Option<M>,
    /// `C` and `'t` appear only in the defaults and bounds.
    _marker: PhantomData<&'t mut C>,
    /// The ordinal of the next group to load.
    next_ord: u32,
    /// The loaded key page's layout; `None` when no group is loaded.
    meta: Option<FullMeta>,
    /// The next entry of the loaded key page.
    pos: usize,
    /// The previous key page's `CONT_NEXT`, when the pages are read in
    /// sequence (not after a seek).
    prev_cont_next: Option<bool>,
    /// Read-ahead buffer: pages `span_first ..`, holding the whole groups
    /// `span_ords.0 .. span_ords.1` (an empty range: a spare only).
    span: Option<BlockBuf>,
    span_first: u32,
    span_ords: (u32, u32),
    /// Whether reads grow from one group (slice 041), or are
    /// [`READAHEAD_PAGES`] pages from the first (`Direct`).
    adaptive: bool,
    /// The most pages one read holds (a whole group longer than it is read
    /// whole): [`READAHEAD_PAGES`], or compaction's `P_c` (slice 046).
    max_pages: u64,
    /// Adaptive: the next read's size in groups.
    ra_groups: u64,
    /// A hinted scan's limit (ruling R1): the size starts (and a seek
    /// outside the span starts again) at its [`hint_groups`], and every
    /// read holds at most `hint_groups` of the entries it still asks for.
    /// `None`: no hint (table-level iterators, compaction).
    limit: Option<u64>,
    /// Entries this iterator's source has yielded (counted across a
    /// level's tables): a hinted scan's reads are bounded by what is left.
    yielded: u64,
    /// Ruling L4: the source read with nothing left of its limit, so its
    /// hint is spent: that read was one group, and reads double from it
    /// with no hint cap. Once per source (handed from table to table).
    spent: bool,
    /// Without a cache: the loaded group's byte offset in `span`.
    cur_at: usize,
    /// Through a cache: the loaded group's key page and run pages.
    key: Option<Arc<CachedPage>>,
    runs: Vec<Arc<CachedPage>>,
    entry: PageEntry,
    /// A value that is not one slice of a page: large, or a run value
    /// across run pages read through a cache.
    value: Vec<u8>,
    /// Slice 050 (D): on a shell, where the scan is on index level 0
    /// (`None` before the first seek).
    shell: Option<Box<ShellCursor>>,
    /// Slice 048b (R4): positioned by a reverse call (`seek_for_prev`,
    /// `seek_to_last`): a read on a miss is one ascending block that ends
    /// at the group needed ([`Table2Iter::read_span_rev`]). Cleared by
    /// [`Table2Iter::seek`].
    rev: bool,
    /// IL4 review round 1 (ruling 1): a compaction input (design 06
    /// §I.3.2): checks I6 and I7 as the groups pass. User iterators do not.
    /// Slice MEM-2: and leaves large values unread.
    input: bool,
    /// IL5-IL8 review round 1 (ruling 3 d): the ILV-only state, allocated
    /// once when the iterator is made over an ILV table; `None` over a
    /// runs table, whose per-entry path never looks into it.
    ilv: Option<Box<IlvIterState>>,
    /// IL4 (§I.3.2, I6 and I7): a forward walk's last range end. `None`:
    /// not known (the walk did not start at the table's first key page, or
    /// went back); `Some(None)`: no range yet since the first key page.
    ilv_walk: Option<Option<IlvEnd>>,
    /// The ordinal the walk last loaded forward.
    ilv_walk_ord: Option<u32>,
    /// Slice OPT1 (design 06 §I.6 `Db::stats`): the store's read counters
    /// this scan's ILV page events count into (none for a table outside a
    /// store; a compaction input counts nothing).
    stats: Option<Arc<ReadCounters>>,
    /// Slice OPT1 (speed item 1): where the last packed entry's stored
    /// bytes lie, while they are still there: set as it is yielded,
    /// cleared at every step and by [`Table2Iter::unlend`]
    /// ([`Table2Iter::lent_value`]).
    lent: Option<Src>,
}

/// Slice 050 (D): a scan's place on a shell's index level 0. The
/// iterator's ordinals are `base + j` for entry `j` of the level 0 page it
/// holds (`base` grows by the page's entries at each crossing, so the
/// read-ahead's ordinals stay apart); its reads stay within that page's key
/// pages. A seek descends from the root ([`Table2::shell_descend`]); the
/// next page is reached sideways ([`Table2::shell_advance`], B4). The scan
/// never promotes the table and never reads its region.
struct ShellCursor {
    /// The level 0 page, with its layout; `None`: the scan is past the end.
    page: Option<Arc<CachedPage>>,
    base: u32,
    /// The logical page of each entry's key page: `aux + j + Σ run[t < j]`.
    starts: Vec<u32>,
    /// The separator of the group being loaded (B3 rule 4).
    sep: PageEntry,
    /// The separator of the group loaded before, when the scan loads in
    /// sequence: the bound its successor's first entry follows.
    prev: PageEntry,
}

impl ShellCursor {
    fn new() -> ShellCursor {
        ShellCursor {
            page: None,
            base: 0,
            starts: Vec::new(),
            sep: scratch_entry(),
            prev: scratch_entry(),
        }
    }

    /// One past the last ordinal of the held page (`0` past the end).
    fn end(&self) -> u32 {
        match self.page {
            Some(_) => self.base + self.starts.len() as u32,
            None => 0,
        }
    }

    /// Holds level 0 page `page` from ordinal `base`, its key pages from
    /// its `aux` (`check_children` bounded them within the group region).
    fn hold(&mut self, page: Arc<CachedPage>, base: u32, k: &'static Kernels) -> Result<()> {
        self.starts.clear();
        {
            let v = page
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            let mut at = u64::from(v.aux());
            for pair in v.vheap().as_chunks::<2>().0.iter().take(v.len()) {
                self.starts
                    .push(u32::try_from(at).map_err(|_| corrupt("a key page past 2^32"))?);
                at += 1 + u64::from(pair[0]);
            }
            if self.starts.len() != v.len() {
                return Err(corrupt("a level 0 entry past its page"));
            }
        }
        if let Some(old) = self.page.replace(page) {
            recycle(old);
        }
        self.base = base;
        Ok(())
    }

    /// Ends the scan.
    fn finish(&mut self) {
        if let Some(old) = self.page.take() {
            recycle(old);
        }
        self.starts.clear();
    }

    /// Group `ord`'s place: its key page, `run` and `front`.
    fn loc(&self, ord: u32, k: &'static Kernels) -> Result<GroupLoc> {
        let page = self
            .page
            .as_ref()
            .ok_or_else(|| corrupt("the scan is past the end"))?;
        let j = ord
            .checked_sub(self.base)
            .ok_or_else(|| corrupt("a key page before the held index page"))?
            as usize;
        let v = page
            .view(k)
            .ok_or_else(|| corrupt("an index page with no layout"))?;
        match (
            self.starts.get(j),
            v.vheap().get(2 * j),
            v.vheap().get(2 * j + 1),
        ) {
            (Some(&at), Some(&run), Some(&front)) => Ok(GroupLoc {
                ordinal: ord,
                page: at,
                run,
                front,
            }),
            _ => Err(corrupt("a key page past the held index page")),
        }
    }
}

impl<C: Table2Cache + ?Sized, T: Borrow<Table2>, M: BorrowMut<C>> std::fmt::Debug
    for Table2Iter<'_, C, T, M>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table2Iter")
            .field("next_ord", &self.next_ord)
            .field("pos", &self.pos)
            .field("cached", &self.cache.is_some())
            .finish_non_exhaustive()
    }
}

/// IL5-IL8 review round 1 (ruling 3 d): a [`Table2Iter`]'s state over an
/// ILV table, boxed so a runs table's iterator stays as small as before
/// and its per-entry path tests none of it.
#[derive(Debug, Default)]
struct IlvIterState {
    /// IL6 (design 06 §I.3.2, §I.4.3): with no cache, a 4 KiB buffer
    /// holding `carried_lp`, the carried page of a group whose span read
    /// did not hold it (read apart, one page).
    carried: Vec<u8>,
    carried_lp: Option<u32>,
    /// IL6 (IL4 review round 1, ruling 2: span lending): with no cache, a
    /// loaded group with a carried page and own pages has its key page
    /// moved into `carried` and its carried page copied into the key
    /// page's slot (this logical page, at this offset), so its covered
    /// pages lie contiguous in the read-ahead buffer and every value is
    /// lent with no copy. The iterator's `cur_at` is then [`MOVED_KEY`].
    /// Cleared as the next group loads.
    moved: Option<(u32, usize)>,
    /// IL6: the logical pages `[first, end)` of this table the read-ahead
    /// buffer holds (empty: none, as a spare handed over by another
    /// table's iterator).
    span_pages: (u32, u32),
    /// IL6 (§I.3.2): replacements of the read-ahead buffer and of
    /// `carried` so far, so a memo of bytes checked in a buffer is never
    /// used for bytes it did not see.
    ilv_gen: u64,
    /// IL6 (§I.3.2, L2 c): the last verified group's first and last covered
    /// pages ([`IlvMemo`]).
    memo: [Option<IlvMemo>; 2],
    /// IL7 (§I.3.2, L4): bit `j`: covered page `j` of the loaded group (a
    /// `fill_ck` load through a cache) is a hole: `runs[j]` is a
    /// placeholder, filled before any value touching it is lent.
    holes: u64,
    /// IL7: through a cache, the key of the seek loading its group
    /// (`seek_pending`), so `fill_ck` knows the scan's first entry before
    /// it reads.
    seek_key: Vec<u8>,
    seek_pending: bool,
    /// IL7: the next forward read's first page, when `fill_ck` reads from
    /// the first needed page the cache lacks.
    span_start_at: Option<u32>,
}

/// The iterator's `cur_at` while the loaded group's key page is moved
/// into the carried-page buffer ([`IlvIterState::moved`]): no offset of
/// the read-ahead buffer, so the per-entry key-page lookup a runs table
/// makes ([`fast_key_page`]) fails over to [`moved_key_page`] only then.
const MOVED_KEY: usize = usize::MAX;

/// IL6 (design 06 §I.3.2, L2 c): a covered page a scan verified: its
/// logical page, the `rhash` it hashed to, and the frame holding the bytes
/// (through a cache) or the buffer generation they were checked in (no
/// cache). 32 bytes.
#[derive(Debug, Clone)]
struct IlvMemo {
    lp: u32,
    hash: u64,
    generation: u64,
    frame: Option<Arc<CachedPage>>,
}

/// IL6: where a covered page is in an iterator with no cache: at this
/// offset of the read-ahead buffer, or in the carried-page buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IlvLoc {
    Span(usize),
    Carried,
}

/// IL6: where logical page `lp` is in an iterator with no cache, from its
/// read-ahead buffer's pages `span_pages`, its carried page, and `moved`:
/// the carried page copied into the loaded group's key-page slot (logical
/// page, offset; [`Table2Iter::ilv_direct`]).
#[inline]
fn ilv_loc_of(
    span_pages: (u32, u32),
    carried_lp: Option<u32>,
    moved: Option<(u32, usize)>,
    lp: u32,
) -> Option<IlvLoc> {
    if let Some((m, at)) = moved
        && m == lp
    {
        Some(IlvLoc::Span(at))
    } else if (span_pages.0..span_pages.1).contains(&lp) {
        Some(IlvLoc::Span((lp - span_pages.0) as usize * PAGE_SIZE))
    } else if carried_lp == Some(lp) {
        Some(IlvLoc::Carried)
    } else {
        None
    }
}

/// IL6: the page at `loc`.
#[inline]
fn ilv_loc_bytes<'b>(
    span: Option<&'b [u8]>,
    carried: &'b [u8],
    loc: IlvLoc,
) -> Option<&'b PageBuf> {
    match loc {
        IlvLoc::Span(at) => span.and_then(|b| page_at(b, at)),
        IlvLoc::Carried => page_at(carried, 0),
    }
}

/// IL6: ILV key page `v`'s `covered` covered pages, as `(logical page,
/// rhash)` into `want`: the count, `1..=64`. `Corruption` for a page at or
/// past `group_pages` (I4) or a missing hash.
fn ilv_want(
    v: &KeyPageView<'_>,
    covered: u32,
    group_pages: u32,
    want: &mut [(u32, u64); MAX_RUN_PAGES],
) -> Result<usize> {
    let n = covered as usize;
    if !(1..=MAX_RUN_PAGES).contains(&n) {
        return Err(corrupt("an ILV range of more than 64 pages"));
    }
    for (j, w) in want.iter_mut().enumerate().take(n) {
        let lp = v
            .covered_page(j as u32)
            .filter(|&lp| lp < group_pages)
            .ok_or_else(|| corrupt("a covered page past the group region"))?;
        let h = v
            .covered_hash(j as u32)
            .ok_or_else(|| corrupt("a covered page with no rhash entry"))?;
        *w = (lp, h);
    }
    Ok(n)
}

/// IL6 (design 06 §I.3.2): where ILV value `sp` of key page `v` is lent
/// from: through a cache, one covered page's frame in `runs`; with none,
/// the read-ahead buffer (`span`, holding pages `span_pages`) when its
/// pages lie there contiguously, or the carried-page buffer; otherwise its
/// pieces stitched into `value` (`Src::Owned`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn ilv_src(
    v: &KeyPageView<'_>,
    sp: &IlvSpan,
    cached: bool,
    runs: &[Arc<CachedPage>],
    span_pages: (u32, u32),
    carried_lp: Option<u32>,
    moved: Option<(u32, usize)>,
    span: Option<&[u8]>,
    carried: &[u8],
    value: &mut Vec<u8>,
) -> Result<Src> {
    let past = || corrupt("a value past its key page's covered pages");
    if cached {
        if sp.j0 == sp.j1 {
            let (lo, hi) = sp.piece(sp.j0);
            return Ok(Src::RunPage(sp.j0 as usize, lo, hi));
        }
        value.clear();
        for j in sp.j0..=sp.j1 {
            let (lo, hi) = sp.piece(j);
            let b = runs
                .get(j as usize)
                .and_then(|r| r.bytes().get(lo..hi))
                .ok_or_else(past)?;
            value.extend_from_slice(b);
        }
        return Ok(Src::Owned);
    }
    let loc = |j: u32| {
        v.covered_page(j)
            .and_then(|lp| ilv_loc_of(span_pages, carried_lp, moved, lp))
            .ok_or_else(past)
    };
    let (lo0, _) = sp.piece(sp.j0);
    let first = loc(sp.j0)?;
    if sp.j0 == sp.j1 {
        let (_, hi) = sp.piece(sp.j0);
        return Ok(match first {
            IlvLoc::Span(at) => Src::Span(at + lo0, at + hi),
            IlvLoc::Carried => Src::Carried(lo0, hi),
        });
    }
    // Contiguous in the read-ahead buffer: lent in one slice.
    if let IlvLoc::Span(at0) = first {
        let mut ok = true;
        for j in sp.j0 + 1..=sp.j1 {
            if loc(j)? != IlvLoc::Span(at0 + (j - sp.j0) as usize * PAGE_SIZE) {
                ok = false;
                break;
            }
        }
        if ok {
            let (_, hi) = sp.piece(sp.j1);
            let end = at0 + (sp.j1 - sp.j0) as usize * PAGE_SIZE + hi;
            return Ok(Src::Span(at0 + lo0, end));
        }
    }
    value.clear();
    for j in sp.j0..=sp.j1 {
        let (lo, hi) = sp.piece(j);
        let b = ilv_loc_bytes(span, carried, loc(j)?)
            .and_then(|p| p.get(lo..hi))
            .ok_or_else(past)?;
        value.extend_from_slice(b);
    }
    Ok(Src::Owned)
}

/// Where an entry's value bytes are in the iterator.
#[derive(Debug, Clone, Copy)]
enum Src {
    Empty,
    /// Bytes of the read-ahead buffer.
    Span(usize, usize),
    /// Bytes of the cached key page.
    KeyPage(usize, usize),
    /// Bytes of cached run page `j`.
    RunPage(usize, usize, usize),
    /// `value`.
    Owned,
    /// IL6: bytes of the carried-page buffer.
    Carried(usize, usize),
}

/// The loaded group's key page as a runs table finds it: the cached one,
/// or the read-ahead buffer's at `cur_at` (by fields, so the caller may
/// borrow other fields). `None` also while an ILV group's key page is
/// moved ([`MOVED_KEY`]): see [`loaded_key_page`].
#[inline(always)]
fn fast_key_page<'b>(
    cached: bool,
    key: &'b Option<Arc<CachedPage>>,
    span: &'b Option<BlockBuf>,
    cur_at: usize,
) -> Option<&'b PageBuf> {
    if cached {
        key.as_ref().map(|k| k.bytes())
    } else {
        span.as_deref().and_then(|b| page_at(b, cur_at))
    }
}

/// IL6: the loaded ILV group's key page moved into the carried-page buffer
/// ([`IlvIterState::moved`]); out of line, so the runs path never pays for
/// it.
#[cold]
#[inline(never)]
fn moved_key_page(ilv: &Option<Box<IlvIterState>>) -> Result<&PageBuf> {
    ilv.as_deref()
        .filter(|s| s.moved.is_some())
        .and_then(|s| page_at(&s.carried, 0))
        .ok_or_else(|| corrupt("no group loaded"))
}

/// The loaded group's key page: [`fast_key_page`], else the moved one.
#[inline(always)]
fn loaded_key_page<'b>(
    cached: bool,
    key: &'b Option<Arc<CachedPage>>,
    span: &'b Option<BlockBuf>,
    cur_at: usize,
    ilv: &'b Option<Box<IlvIterState>>,
) -> Result<&'b PageBuf> {
    match fast_key_page(cached, key, span, cur_at) {
        Some(p) => Ok(p),
        None => moved_key_page(ilv),
    }
}

/// `buf[at .. at + 4096]` as a page.
fn page_at(buf: &[u8], at: usize) -> Option<&PageBuf> {
    buf.get(at..at.checked_add(PAGE_SIZE)?)
        .and_then(|s| s.try_into().ok())
}

/// The table `t` lends (by `Borrow<Table2>` alone, so that `&Table2`'s
/// other `Borrow` impls do not make the call ambiguous). Takes the field,
/// so the caller may borrow the iterator's other fields.
#[inline]
fn lent<T: Borrow<Table2>>(t: &T) -> &Table2 {
    <T as Borrow<Table2>>::borrow(t)
}

/// The cache `m` lends, as [`lent`].
#[inline]
fn lent_cache<C: ?Sized, M: BorrowMut<C>>(m: &mut Option<M>) -> Option<&mut C> {
    m.as_mut().map(<M as BorrowMut<C>>::borrow_mut)
}

impl<'t, C: Table2Cache + ?Sized, T: Borrow<Table2>, M: BorrowMut<C>> Table2Iter<'t, C, T, M> {
    fn new(table: T, cache: Option<M>) -> Self {
        let adaptive = cache.is_some();
        let ilv = lent(&table)
            .is_ilv()
            .then(|| Box::new(IlvIterState::default()));
        Table2Iter {
            table,
            cache,
            _marker: PhantomData,
            next_ord: 0,
            meta: None,
            pos: 0,
            prev_cont_next: None,
            span: None,
            span_first: 0,
            span_ords: (0, 0),
            adaptive,
            max_pages: READAHEAD_PAGES,
            ra_groups: 1,
            limit: None,
            yielded: 0,
            spent: false,
            cur_at: 0,
            key: None,
            // Pre-sized to their largest (slice 040 review, change 3): a
            // group's run pages, the longest key and a page of value, so
            // that passing entries allocates nothing as they vary (slice
            // 019's scan bound). A value across run pages longer than a
            // page, or a large one, grows `value`.
            runs: Vec::with_capacity(MAX_RUN_PAGES),
            entry: PageEntry {
                key: Vec::with_capacity(MAX_KEY_LEN),
                seq: 0,
                kind: ValueKind::Inline,
                same_key: false,
                value: ValueLoc::None,
            },
            value: Vec::with_capacity(PAGE_SIZE),
            shell: None,
            rev: false,
            input: false,
            ilv,
            ilv_walk: None,
            ilv_walk_ord: None,
            stats: None,
            lent: None,
        }
    }

    /// Slice 050: group `ord`'s place, from the resident level 0 or the
    /// shell's held index page.
    fn loc(&self, ord: u32) -> Result<GroupLoc> {
        let t = lent(&self.table);
        match &self.shell {
            Some(c) => c.loc(ord, t.kernels),
            None => t.loc(ord),
        }
    }

    /// One past the last ordinal the iterator can load without crossing to
    /// another index page: `key_pages` on a Full table.
    fn end_ord(&self) -> u32 {
        let t = lent(&self.table);
        if t.shell().is_some() {
            self.shell.as_ref().map_or(0, |c| c.end())
        } else {
            t.footer.key_pages
        }
    }

    /// Ends the iteration (after an error, or past the end).
    fn finish(&mut self) {
        self.next_ord = self.end_ord();
        if let Some(c) = self.shell.as_mut() {
            c.finish();
            self.next_ord = 0;
        }
    }

    /// The separator of the group being loaded, on a shell (B3 rule 4).
    fn sep(&self, g: &GroupLoc) -> Option<Sep<'_>> {
        let t = lent(&self.table);
        let c = self.shell.as_ref()?;
        Some(t.sep_of(&c.sep, g))
    }

    /// Slice 050 (D): on a shell whose held index page is done, the next
    /// level 0 page (B4); `false` past the table's last key page (and on a
    /// Full table, whose level 0 is all resident).
    fn cross(&mut self) -> Result<bool> {
        let t = lent(&self.table);
        let (Some(sh), Some(c)) = (t.shell(), self.shell.as_mut()) else {
            return Ok(false);
        };
        let Some(page) = c.page.clone() else {
            return Ok(false);
        };
        let n = c.starts.len();
        let (Some(last), Some(&at)) = (n.checked_sub(1), c.starts.last()) else {
            c.finish();
            return Err(corrupt("an index page with no entries"));
        };
        let mut cur = L0At {
            page: Held::Page(page),
            i: last,
            at,
        };
        let mut sc = ReadScratch::new();
        let mut fresh = Fresh::new();
        let id = t.footer.object_id;
        let r = match lent_cache(&mut self.cache) {
            Some(cache) => {
                let r = t.shell_advance(sh, &mut cur, cache, &mut sc, &mut fresh);
                if r.is_ok() {
                    fresh.admit(cache, id);
                }
                r
            }
            None => t.shell_advance(sh, &mut cur, &mut NoCache, &mut sc, &mut fresh),
        };
        fresh.discard();
        match r {
            Ok(true) => {
                let base = c.base + n as u32;
                if let Err(e) = c.hold(cur.page.into_arc(), base, t.kernels) {
                    c.finish();
                    return Err(e);
                }
                self.next_ord = base;
                Ok(true)
            }
            Ok(false) => {
                cur.page.release();
                c.finish();
                self.next_ord = 0;
                Ok(false)
            }
            Err(e) => {
                cur.page.release();
                c.finish();
                self.next_ord = 0;
                Err(e)
            }
        }
    }

    /// Slice 050 (D): a seek on a shell: the descent from the root, by user
    /// key (`v.seek`), to the level 0 entry whose key page holds the first
    /// entry `≥ key`; that page's group is loaded. Past the end: none.
    fn shell_seek(&mut self, key: &[u8]) -> Result<()> {
        let t = lent(&self.table);
        let Some(sh) = t.shell() else {
            return Err(corrupt("a shell seek on a Full table"));
        };
        let c = self
            .shell
            .get_or_insert_with(|| Box::new(ShellCursor::new()));
        self.meta = None;
        self.prev_cont_next = None;
        // The read-ahead's ordinals start again: nothing in it is reused.
        self.span_ords = (0, 0);
        self.ra_groups = 1;
        let mut sc = ReadScratch::new();
        let mut fresh = Fresh::new();
        let id = t.footer.object_id;
        let r = match lent_cache(&mut self.cache) {
            Some(cache) => {
                let r = t.shell_descend(sh, key, None, cache, &mut sc, &mut fresh);
                if r.is_ok() {
                    fresh.admit(cache, id);
                }
                r
            }
            None => t.shell_descend(sh, key, None, &mut NoCache, &mut sc, &mut fresh),
        };
        fresh.discard();
        let at = match r {
            Ok(Some(at)) => at,
            Ok(None) => {
                c.finish();
                self.next_ord = 0;
                return Ok(());
            }
            Err(e) => {
                c.finish();
                self.next_ord = 0;
                return Err(e);
            }
        };
        let ord = at.i as u32;
        if let Err(e) = c.hold(at.page.into_arc(), 0, t.kernels) {
            c.finish();
            self.next_ord = 0;
            return Err(e);
        }
        self.ra_groups = self.initial_groups();
        let k = t.kernels;
        self.load(ord)?;
        if let Some(meta) = self.meta {
            let pos = KeyPageView::attach_full(self.key_bytes()?, k, &meta).seek(key);
            self.pos = pos;
        }
        Ok(())
    }

    /// Makes the reads adaptive (slice 041): one group first, then
    /// doubling up to [`READAHEAD_PAGES`] pages. An iterator through a
    /// cache is adaptive already; this is for a user scan of a store with
    /// no cache, whose iterator reads the file.
    pub(crate) fn adaptive(mut self) -> Self {
        self.adaptive = true;
        self
    }

    /// Caps each read at `pages` pages, within `1..=READAHEAD_PAGES`
    /// (slice 046: compaction's `P_c`). A group longer than that is still
    /// read whole.
    pub(crate) fn with_max_pages(mut self, pages: u64) -> Self {
        self.max_pages = pages.clamp(1, READAHEAD_PAGES);
        self
    }

    /// IL4 review round 1 (ruling 1): a compaction input (design 06
    /// §I.3.2): checks I6 and I7 as the groups pass, and lends an ILV
    /// group's covered pages from the read-ahead buffer (§I.4.3). For an
    /// iterator with no cache that reads forward. Slice MEM-2: it reads no
    /// large value: such an entry has an empty `value`, and
    /// [`Table2Iter::large_input`] says where the value is.
    pub(crate) fn compaction_input(mut self) -> Self {
        self.input = true;
        self
    }

    /// Slice OPT1 (design 06 §I.6 `Db::stats`): counts the scan's ILV page
    /// events (carried pages read apart, memo reuses, `fill_ck` loads,
    /// holes filled) into `stats`, a store's read counters.
    pub(crate) fn with_read_stats(mut self, stats: Option<Arc<ReadCounters>>) -> Self {
        self.stats = stats;
        self
    }

    /// Sizes the reads from a scan's `limit` (slice 041, ruling R1): the
    /// first read (and the first after a seek outside the span) holds at
    /// most [`hint_groups`] groups of `limit`, and every read at most
    /// `hint_groups` of the entries the source still asks for (`limit`
    /// less those it yielded); the size doubles from the hint as before,
    /// within those caps and [`READAHEAD_PAGES`] pages. Once nothing is
    /// left of `limit` the hint is spent (ruling L4): the next read is one
    /// group, and reads double from it uncapped. For an adaptive iterator
    /// (an engine scan's).
    pub(crate) fn hinted(mut self, limit: usize) -> Self {
        self.limit = Some(u64::try_from(limit).unwrap_or(u64::MAX));
        self.ra_groups = self.initial_groups();
        self
    }

    /// The size a read starts at: one group, or a hinted scan's hint.
    fn initial_groups(&self) -> u64 {
        match self.limit {
            Some(l) => {
                let f = &lent(&self.table).footer;
                hint_groups(f.entries, f.key_pages, l).clamp(1, READAHEAD_PAGES)
            }
            None => 1,
        }
    }

    /// Starts from the read-ahead state another iterator of the same scan
    /// handed over ([`Table2Iter::take_read_ahead`]): its buffer becomes
    /// this iterator's spare, its size (if any) the next read's, and its
    /// count of entries yielded and its spent hint this one's.
    pub(crate) fn with_read_ahead(mut self, ra: ReadAhead) -> Self {
        self.span = ra.buf;
        self.span_ords = (0, 0);
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (0, 0);
        }
        if let Some(g) = ra.groups {
            self.ra_groups = g.clamp(1, READAHEAD_PAGES);
        }
        self.yielded = ra.yielded;
        self.spent = ra.spent;
        self
    }

    /// Hands the read-ahead buffer, the next read's size, the count of
    /// entries yielded and the spent hint to the scan's next iterator,
    /// leaving no buffer
    /// here. The groups the buffer held are forgotten.
    pub(crate) fn take_read_ahead(&mut self) -> ReadAhead {
        self.span_ords = (0, 0);
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (0, 0);
        }
        ReadAhead {
            buf: self.span.take(),
            groups: Some(self.ra_groups),
            yielded: self.yielded,
            spent: self.spent,
        }
    }

    /// Bytes of buffers this iterator holds (slice 048a, P3: a long-lived
    /// iterator charges them): the read-ahead buffer, the value and key
    /// buffers and the run-page list; over an ILV table also its boxed
    /// state ([`IlvIterState`]: the memo, the hole mask, the seek key and
    /// the carried-page buffer, §I.4.3).
    pub(crate) fn buffer_bytes(&self) -> usize {
        self.span.as_ref().map_or(0, BlockBuf::alloc_len)
            + self.value.capacity()
            + self.entry.key.capacity()
            + self.runs.capacity() * size_of::<Arc<CachedPage>>()
            + self.ilv.as_deref().map_or(0, |st| {
                size_of::<IlvIterState>() + st.carried.capacity() + st.seek_key.capacity()
            })
    }

    /// Whether the read-ahead buffer holds group `ord`.
    #[inline]
    fn in_span(&self, ord: u32) -> bool {
        (self.span_ords.0..self.span_ords.1).contains(&ord)
    }

    /// Positions before the first entry whose user key is `≥ key`.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        self.rev = false;
        if lent(&self.table).is_shell() {
            return self.shell_seek(key);
        }
        let t = lent(&self.table);
        let (k, key_pages) = (t.kernels, t.footer.key_pages);
        self.meta = None;
        self.prev_cont_next = None;
        let i = t.fence.index().search_seek(&t.level0, key, k);
        let ord = u32::try_from(i).unwrap_or(u32::MAX);
        if ord >= key_pages {
            self.next_ord = key_pages;
            return Ok(());
        }
        // A seek outside the span starts the read size again (slice 041:
        // one group, or the scan's hint, ruling R1); inside it, the scan
        // goes on with the size it had.
        if !self.in_span(ord) {
            self.ra_groups = self.initial_groups();
        }
        // IL7: through a cache, an ILV group's `fill_ck` reads from the
        // seek's entry on.
        let ck = self.cache.is_some();
        if ck && let Some(st) = self.ilv.as_deref_mut() {
            st.seek_key.clear();
            st.seek_key.extend_from_slice(key);
            st.seek_pending = true;
        }
        let r = self.load(ord);
        if let Some(st) = self.ilv.as_deref_mut() {
            st.seek_pending = false;
        }
        r?;
        if let Some(meta) = self.meta {
            let pos = KeyPageView::attach_full(self.key_bytes()?, k, &meta).seek(key);
            self.pos = pos;
        }
        Ok(())
    }

    /// The loaded group's key page.
    #[inline(always)]
    fn key_bytes(&self) -> Result<&PageBuf> {
        loaded_key_page(
            self.cache.is_some(),
            &self.key,
            &self.span,
            self.cur_at,
            &self.ilv,
        )
    }

    /// Reads the groups from `ord` on into the reused buffer: whole
    /// groups, at least group `ord`, up to [`READAHEAD_PAGES`] pages, and
    /// when adaptive at most `ra_groups` groups, which then doubles (slice
    /// 041); a hinted scan's read also at most [`hint_groups`] of the
    /// entries it still asks for (ruling R1), while it asks for some. The
    /// first read with none left (the merge's peek, or a scan whose
    /// entries were shadowed) spends the hint (ruling L4): it is one group,
    /// and the reads after it double from there with no hint cap.
    fn read_span(&mut self, ord: u32) -> Result<()> {
        if self.rev && !planted(Canary::RevSpanStartsAtGroup) {
            return self.read_span_rev(ord);
        }
        let g = self.loc(ord)?;
        let end_ord = self.end_ord();
        let t = lent(&self.table);
        let limit = if self.adaptive {
            let cap = match self.limit {
                None => u64::MAX,
                Some(l) => match l.saturating_sub(self.yielded) {
                    0 => {
                        if !self.spent {
                            self.spent = true;
                            self.ra_groups = 1;
                        }
                        u64::MAX
                    }
                    left => hint_groups(t.footer.entries, t.footer.key_pages, left),
                },
            };
            self.ra_groups.min(cap)
        } else {
            u64::MAX
        };
        // IL6 (design 06 §I.3.2): an ILV span starts at its first group's
        // carried page (level 0's walk; the key page when it sees none),
        // which counts toward the read's pages; IL7: or where `fill_ck`
        // says.
        let mut start = u64::from(g.page);
        if let Some(st) = self.ilv.as_deref() {
            if let Some(at) = st.span_start_at {
                start = u64::from(at);
            } else if let Some(c) = self.walk_carried(ord) {
                start = u64::from(c);
            }
            // IL5-IL8 review round 1 (ruling 1): the carried page counts
            // toward the cap. A first group that passes it only through its
            // carried page is read from its key page; the carried page is
            // then fetched apart (one page, counted) by the group's load
            // (`move_key_page`, `read_carried`, `ilv_cached_span`), or is a
            // hole `fill_ck` leaves.
            let gend = u64::from(g.page) + 1 + u64::from(g.run);
            if start < u64::from(g.page) && gend - start > self.max_pages {
                start = u64::from(g.page);
            }
        }
        let mut end = u64::from(g.page);
        let mut o = ord;
        while o < end_ord && u64::from(o - ord) < limit {
            let go = self.loc(o)?;
            // Level 0 tiles the group region (checked at open).
            let gend = u64::from(go.page) + 1 + u64::from(go.run);
            if o > ord && gend - start > self.max_pages {
                break;
            }
            end = gend;
            o += 1;
        }
        if end <= start {
            return Err(corrupt("a read that ends before it starts"));
        }
        // The buffer is reused when it is large enough: a scan's reads
        // allocate only while their size grows.
        self.span_ords = (0, 0);
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (0, 0);
            st.ilv_gen += 1;
        }
        let spare = self.span.take();
        let buf = t.file.read_block(
            start * PAGE_SIZE as u64,
            ((end - start) as usize) * PAGE_SIZE,
            spare,
        )?;
        self.span = Some(buf);
        let (first, last) = (
            u32::try_from(start).map_err(|_| corrupt("a key page past 2^32"))?,
            u32::try_from(end).map_err(|_| corrupt("a key page past 2^32"))?,
        );
        self.span_first = first;
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (first, last);
        }
        self.span_ords = (ord, o);
        if self.adaptive {
            // A group is at least one page, so more than `READAHEAD_PAGES`
            // groups never fit one read.
            self.ra_groups = (self.ra_groups * 2).min(READAHEAD_PAGES);
        }
        Ok(())
    }

    /// Group `g`'s key page and run pages from the read-ahead buffer,
    /// verified; the key page as a view.
    fn verify_from_span(&self, g: &GroupLoc) -> Result<(KeyPageView<'_>, usize)> {
        let t = lent(&self.table);
        let buf = self
            .span
            .as_deref()
            .ok_or_else(|| corrupt("no read-ahead buffer"))?;
        let at = g
            .page
            .checked_sub(self.span_first)
            .map(|d| d as usize * PAGE_SIZE)
            .ok_or_else(|| corrupt(format!("group at {}: not read", g.page)))?;
        let page =
            page_at(buf, at).ok_or_else(|| corrupt(format!("group at {}: not read", g.page)))?;
        let v = t.verify_key_page_full(page, g, self.sep(g).as_ref())?;
        // IL4: an ILV group's value pages are checked as they are gathered
        // (`Table2Iter::load_ilv`).
        if !t.is_ilv() {
            for j in 0..v.run_pages() {
                let rp = page_at(buf, at + (1 + j as usize) * PAGE_SIZE).ok_or_else(|| {
                    corrupt(format!("group at {}: run page {j} not read", g.page))
                })?;
                v.verify_run_page(j, rp)?;
            }
        }
        Ok((v, at))
    }

    /// Group `o` of the read-ahead buffer, verified, as the pages a cache
    /// holds: its key page, returned, and its run pages, into `runs`.
    fn verified_group(
        &self,
        o: u32,
        runs: &mut Vec<Arc<CachedPage>>,
    ) -> Result<(GroupLoc, Arc<CachedPage>)> {
        // Slice 054: the frames come through the cache's arena.
        let arena = self
            .cache
            .as_ref()
            .and_then(|m| <M as std::borrow::Borrow<C>>::borrow(m).frames());
        let g = self.loc(o)?;
        let (v, at) = self.verify_from_span(&g)?;
        let buf = self.span.as_deref().unwrap_or_default();
        let run_pages = if lent(&self.table).is_ilv() {
            0
        } else {
            v.run_pages()
        };
        for j in 0..run_pages {
            let rp = page_at(buf, at + (1 + j as usize) * PAGE_SIZE)
                .ok_or_else(|| corrupt("a run page not read"))?;
            count_check();
            // Copied once into a frame: a spare of this thread's, else a
            // new one (slice 045).
            runs.push(CachedPage::copied(None, rp, arena));
        }
        let key = CachedPage::copied(Some(v.detach()), v.page_bytes(), arena);
        Ok((g, key))
    }

    /// Through a cache, on a miss: group `ord` from the read-ahead buffer
    /// (read ahead from `ord` first if the buffer does not hold it),
    /// verified, its pages inserted and kept. Only this group is verified
    /// and inserted: the groups after it in the buffer wait until the scan
    /// reaches them (slice 041), so a scan that stops early leaves them
    /// unverified and uncached, and a bad one is reported when reached
    /// (ruling 8 of slice 038).
    fn fill(&mut self, ord: u32) -> Result<()> {
        let id = lent(&self.table).footer.object_id;
        if !self.in_span(ord) {
            self.read_span(ord)?;
        }
        let mut runs = std::mem::take(&mut self.runs);
        runs.clear();
        let verified = self.verified_group(ord, &mut runs);
        let (g, key) = match verified {
            Ok(r) => r,
            Err(e) => {
                runs.clear();
                self.runs = runs;
                return Err(e);
            }
        };
        let Some(cache) = lent_cache(&mut self.cache) else {
            return Err(corrupt("no cache"));
        };
        // Slice 062: the key page a scan read is `Normal` whatever its
        // runs: a scan's key pages do not take protection (a point read's
        // do, `key_priority`), so a long scan of key pages with runs does
        // not overflow the protected class and demote the hot key pages
        // point reads made `Protected`. A key page the cache already holds
        // keeps its class (the insert is held). Slice 043: the run pages a
        // scan read are `Low`, the first to go (every run page of a group
        // the scan reaches; only the needed ones is G6's).
        // Pages the inserts evict become this thread's spares when no one
        // else holds them (slice 045).
        admit(
            cache,
            id,
            g.page,
            PageClass::Key,
            Arc::clone(&key),
            Priority::Normal,
        );
        for (j, r) in runs.iter().enumerate() {
            admit(
                cache,
                id,
                g.page + 1 + j as u32,
                PageClass::Run,
                Arc::clone(r),
                Priority::Low,
            );
        }
        self.key = Some(key);
        self.runs = runs;
        Ok(())
    }

    /// Group `ord` through the cache: every page a hit, or a fill.
    fn load_cached(&mut self, g: &GroupLoc) -> Result<()> {
        if lent(&self.table).is_ilv() {
            return self.load_cached_ilv(g);
        }
        let t = lent(&self.table);
        let id = t.footer.object_id;
        self.runs.clear();
        let Some(cache) = lent_cache(&mut self.cache) else {
            return Err(corrupt("no cache"));
        };
        let mut hit = false;
        if let Some(kp) = cache.get(id, g.page, PageClass::Key) {
            let Some(m) = kp.meta else {
                return Err(corrupt("the cache returned a run page for a key page"));
            };
            hit = true;
            let run_pages = KeyPageView::attach(kp.bytes(), t.kernels, m).run_pages();
            for j in 0..run_pages {
                match cache.get(id, g.page + 1 + j, PageClass::Run) {
                    Some(r) => self.runs.push(run_hit(r)?),
                    None => {
                        hit = false;
                        break;
                    }
                }
            }
            self.key = Some(kp);
        }
        if !hit {
            self.fill(g.ordinal)?;
        }
        Ok(())
    }

    /// Loads group `ord` (from the cache, or read ahead and verified) and
    /// checks its key page against the page before.
    fn load(&mut self, ord: u32) -> Result<()> {
        let r = self.load_inner(ord);
        if r.is_err() {
            // Ends the iteration on an error.
            self.finish();
        }
        r
    }

    fn load_inner(&mut self, ord: u32) -> Result<()> {
        let k = lent(&self.table).kernels;
        let in_seq = self.prev_cont_next.is_some();
        let (g, meta) = self.load_group(ord)?;
        if self.input && lent(&self.table).is_ilv() {
            self.ilv_walk_step(ord, in_seq, &meta)?;
        }
        let t = lent(&self.table);
        let v = KeyPageView::attach_full(self.key_bytes()?, k, &meta);
        if let Some(prev_next) = self.prev_cont_next {
            if prev_next != v.cont_prev() {
                return Err(corrupt(format!(
                    "key page at {}: CONT_PREV disagrees with the previous CONT_NEXT",
                    g.page
                )));
            }
            let before = match &self.shell {
                Some(c) => Some((c.prev.key.as_slice(), c.prev.seq)),
                None => ord.checked_sub(1).and_then(|p| t.group_last(p)),
            };
            let Some((pk, ps)) = before else {
                return Err(corrupt("no key page before"));
            };
            if !order_across(v.cmp_key(0, pk), ps, v.seq_at(0), v.cont_prev()) {
                return Err(corrupt(format!(
                    "key page at {}: out of internal order with the previous key page",
                    g.page
                )));
            }
        }
        self.prev_cont_next = Some(v.cont_next());
        self.meta = Some(meta);
        self.pos = 0;
        self.next_ord = ord + 1;
        Ok(())
    }

    /// Group `ord`'s key page (and run pages) loaded, from the cache or
    /// read and verified, with nothing checked against a neighbour: the
    /// part of a load both directions share. On a shell, the group's
    /// separator becomes `sep` (the one before moves to `prev`).
    #[inline(always)]
    fn load_group(&mut self, ord: u32) -> Result<(GroupLoc, FullMeta)> {
        let k = lent(&self.table).kernels;
        self.meta = None;
        // The key page is read from its slot again (the group a key move
        // changed left the span with it).
        if let Some(st) = self.ilv.as_deref_mut() {
            st.moved = None;
        }
        let g = self.loc(ord)?;
        if let Some(c) = self.shell.as_mut() {
            // The separator before becomes the bound (in sequence).
            std::mem::swap(&mut c.prev, &mut c.sep);
            let page = c
                .page
                .as_ref()
                .ok_or_else(|| corrupt("the scan is past the end"))?;
            let v = page
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            v.entry_into((ord - c.base) as usize, &mut c.sep);
        }
        let meta = if self.cache.is_some() {
            self.key = None;
            self.load_cached(&g)?;
            let kp = self.key.as_ref().ok_or_else(|| corrupt("no key page"))?;
            let v = kp
                .view(k)
                .ok_or_else(|| corrupt("a run page cached as a key page"))?;
            v.detach_full()
        } else {
            if !self.in_span(ord) {
                self.read_span(ord)?;
            }
            let (v, at) = self.verify_from_span(&g)?;
            let m = v.detach_full();
            self.cur_at = at;
            if lent(&self.table).is_ilv() {
                self.ilv_direct(&g, &m)?;
            }
            m
        };
        Ok((g, meta))
    }

    /// IL6 (design 06 §I.2.5): group `ord`'s carried page from level 0
    /// alone (a Full table's resident level 0, or a shell's held level 0
    /// page); `None` when the walk sees none. Only the read count depends
    /// on it.
    fn walk_carried(&self, ord: u32) -> Option<u32> {
        let t = lent(&self.table);
        match &self.shell {
            Some(c) => {
                let page = c.page.as_ref()?;
                let v = page.view(t.kernels)?;
                let j = ord.checked_sub(c.base)? as usize;
                shell_walk_carried(v.vheap(), j, *c.starts.get(j)?)
            }
            None => {
                let g = t.group(ord)?;
                t.l0_carried(ord, g.page)
            }
        }
    }

    /// IL6 (§I.3.2, L2 c): the memo of logical page `lp` when it holds
    /// bytes that hashed to `want` and that this iterator still lends:
    /// through a cache, their frame; with none, bytes checked in the
    /// buffers of the current generation.
    fn memo_of(&self, lp: u32, want: u64) -> Option<&IlvMemo> {
        let cached = self.cache.is_some();
        let st = self.ilv.as_deref()?;
        st.memo.iter().flatten().find(|m| {
            m.lp == lp
                && (m.hash == want || planted(Canary::IlvMemoSkipsCompare))
                && if cached {
                    m.frame.is_some()
                } else {
                    m.generation == st.ilv_gen || planted(Canary::IlvStaleMemo)
                }
        })
    }

    /// The memo's entries ([`IlvIterState::memo`]); none over a runs table.
    fn memos(&self) -> impl Iterator<Item = &IlvMemo> {
        self.ilv
            .as_deref()
            .into_iter()
            .flat_map(|st| st.memo.iter().flatten())
    }

    /// The `Corruption` of covered page `j` (logical page `lp`) of the key
    /// page at `at` failing its `rhash[j]` (`want`): an I8 disagreement when
    /// the memo holds the page under another hash.
    fn ilv_mismatch(&self, at: u32, j: usize, lp: u32, want: u64) -> Error {
        if self.memos().any(|m| m.lp == lp && m.hash != want) {
            corrupt(format!(
                "I8: the key page at {at} disagrees on value page {lp}'s hash with a key page \
                 before it"
            ))
        } else {
            corrupt(format!(
                "value page {lp} does not match rhash[{j}] of the key page at {at}"
            ))
        }
    }

    /// IL6 (I8): through a cache, when the memo holds logical page `lp`
    /// under another hash than `want` (a memo miss): its frame hashed
    /// against `want`, `Corruption` when it fails.
    fn memo_check_disagree(&self, at: u32, j: usize, lp: u32, want: u64) -> Result<()> {
        if planted(Canary::IlvMemoSkipsCompare) {
            return Ok(());
        }
        let k = lent(&self.table).kernels;
        let Some(f) = self
            .memos()
            .find(|m| m.lp == lp && m.hash != want)
            .and_then(|m| m.frame.as_ref())
        else {
            return Ok(());
        };
        if ilv_page_ok(k, f.bytes(), want) {
            count_check();
            return Ok(());
        }
        Err(self.ilv_mismatch(at, j, lp, want))
    }

    /// IL6: the memo of the group whose covered pages are `want` (logical
    /// page, hash), just verified: its first and last pages (none for a
    /// hole), with the current generation and, through a cache, their
    /// frames in `runs`. A group with no range leaves it as it was.
    fn set_memo(&mut self, want: &[(u32, u64)], holes: u64) {
        let Some(last) = want.len().checked_sub(1) else {
            return;
        };
        let cached = self.cache.is_some();
        let runs = &self.runs;
        let Some(st) = self.ilv.as_deref_mut() else {
            return;
        };
        let generation = st.ilv_gen;
        let one = |j: usize| -> Option<IlvMemo> {
            if holes >> j & 1 == 1 {
                return None;
            }
            let (lp, hash) = *want.get(j)?;
            let frame = if cached {
                Some(Arc::clone(runs.get(j)?))
            } else {
                None
            };
            Some(IlvMemo {
                lp,
                hash,
                generation,
                frame,
            })
        };
        st.memo = [one(0), one(last)];
    }

    /// IL6 (§I.3.2): reads logical page `lp` apart into `carried`, one
    /// page: a span that started without its first group's carried page
    /// (level 0's walk could not see it). Counted.
    fn read_carried(&mut self, lp: u32) -> Result<()> {
        let t = lent(&self.table);
        let st = self
            .ilv
            .as_deref_mut()
            .ok_or_else(|| corrupt("an ILV group on a runs iterator"))?;
        if st.carried.capacity() < PAGE_SIZE {
            st.carried = Vec::with_capacity(PAGE_SIZE);
        }
        st.carried.clear();
        st.carried.resize(PAGE_SIZE, 0);
        st.carried_lp = None;
        st.ilv_gen += 1;
        t.file
            .read_exact_at(u64::from(lp) * PAGE_SIZE as u64, &mut st.carried)?;
        st.carried_lp = Some(lp);
        count_carried_apart();
        count_scan(
            self.stats.as_deref(),
            self.input,
            ReadCounter::CarriedApart,
            1,
        );
        Ok(())
    }

    /// IL6 (design 06 §I.3.2; L1, L2 a and c): with no cache, the loaded
    /// ILV group's covered pages, lent where they lie: the read-ahead
    /// buffer, or `carried` for a carried page the span did not hold (read
    /// apart, [`Table2Iter::read_carried`]). Each is hashed against the
    /// key page's `rhash[j]` before any byte of it is lent, unless it is
    /// the group's first or last page and the memo holds it under the same
    /// hash from the same buffer generation. A page that fails is
    /// `Corruption` (I8 when the memo holds it under another hash).
    fn ilv_direct(&mut self, g: &GroupLoc, meta: &FullMeta) -> Result<()> {
        let t = lent(&self.table);
        let (k, gp) = (t.kernels, t.footer.group_pages);
        let mut want = [(0u32, 0u64); MAX_RUN_PAGES];
        let (covered, head) = {
            let page = fast_key_page(false, &self.key, &self.span, self.cur_at)
                .ok_or_else(|| corrupt("no group loaded"))?;
            let v = KeyPageView::attach_full(page, k, meta);
            let Some(r) = v.ilv() else {
                return Ok(());
            };
            (ilv_want(&v, r.covered, gp, &mut want)?, r.head)
        };
        // Bit j: covered page `j` must be hashed whatever the memo holds.
        let mut fresh = 0u64;
        if head > 0 && covered > 1 {
            fresh = self.move_key_page(g, want[0].0)?;
        }
        for (j, &(lp, h)) in want.iter().enumerate().take(covered) {
            let edge = j == 0 || j + 1 == covered;
            let mut loc = self.ilv_loc(lp);
            if edge && fresh >> j & 1 == 0 && loc.is_some() && self.memo_of(lp, h).is_some() {
                count_scan(
                    self.stats.as_deref(),
                    self.input,
                    ReadCounter::MemoReuses,
                    1,
                );
                continue;
            }
            if loc.is_none() {
                if j != 0 || head == 0 {
                    return Err(corrupt(format!(
                        "group at {}: covered page {j} not read",
                        g.page
                    )));
                }
                self.read_carried(lp)?;
                loc = Some(IlvLoc::Carried);
            }
            let page = loc.and_then(|l| self.ilv_page(l)).ok_or_else(|| {
                corrupt(format!("group at {}: covered page {j} not read", g.page))
            })?;
            if !ilv_page_ok(k, page, h) {
                return Err(self.ilv_mismatch(g.page, j, lp, h));
            }
            count_check();
        }
        self.set_memo(&want[..covered], 0);
        Ok(())
    }

    /// IL6: where logical page `lp` is with no cache ([`ilv_loc_of`]).
    fn ilv_loc(&self, lp: u32) -> Option<IlvLoc> {
        let st = self.ilv.as_deref()?;
        ilv_loc_of(st.span_pages, st.carried_lp, st.moved, lp)
    }

    /// IL6: the page at `loc` with no cache ([`ilv_loc_bytes`]).
    fn ilv_page(&self, loc: IlvLoc) -> Option<&PageBuf> {
        let st = self.ilv.as_deref()?;
        ilv_loc_bytes(self.span.as_deref(), &st.carried, loc)
    }

    /// IL6 (IL4 review round 1, ruling 2: span lending; §I.4.3: compaction
    /// inputs hold the span buffer and no copy of a group): with no cache,
    /// loaded group `g` with a carried page (`base`) and own pages. The
    /// group is in the buffer whole (key page and own pages), so its key
    /// page moves into `carried` and the carried page takes its slot:
    /// copied from the buffer; swapped in from `carried` when that holds it
    /// already (IL5-IL8 review round 1, ruling 2: a group before read it
    /// apart, so it is not read again); else read there (one page,
    /// counted). The covered pages then lie contiguous right before the own
    /// pages. The group leaves the buffer's span (on the side the walk moves
    /// away from), so it is never loaded again from the changed slot; the
    /// key page is found by [`moved_key_page`] (`cur_at` is
    /// [`MOVED_KEY`]). Returns bit 0 when the carried page was read (it is
    /// hashed whatever the memo holds). Bytes moved within the buffers keep
    /// their generation: the memo, of this generation only, still decides
    /// whether they are hashed again.
    fn move_key_page(&mut self, g: &GroupLoc, base: u32) -> Result<u64> {
        let key_at = self.cur_at;
        let t = lent(&self.table);
        let rev = self.rev;
        let st = self
            .ilv
            .as_deref_mut()
            .ok_or_else(|| corrupt("an ILV group on a runs iterator"))?;
        let from = ilv_loc_of(st.span_pages, None, None, base);
        if key_at
            != ilv_loc_of(st.span_pages, None, None, g.page).map_or(usize::MAX, |l| match l {
                IlvLoc::Span(at) => at,
                IlvLoc::Carried => usize::MAX,
            })
        {
            return Err(corrupt(format!("group at {}: key page not loaded", g.page)));
        }
        let buf = self
            .span
            .as_deref_mut()
            .ok_or_else(|| corrupt("no read-ahead buffer"))?;
        let slot = key_at
            .checked_add(PAGE_SIZE)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| corrupt(format!("group at {}: not read", g.page)))?;
        let held = st.carried_lp == Some(base) && st.carried.len() == PAGE_SIZE;
        if st.carried.capacity() < PAGE_SIZE {
            st.carried = Vec::with_capacity(PAGE_SIZE);
        }
        // The group leaves the span before its slot changes (a failed read
        // below leaves it never loaded from there again).
        if rev {
            self.span_ords.1 = self.span_ords.1.min(g.ordinal);
        } else {
            self.span_ords.0 = self.span_ords.0.max(g.ordinal.saturating_add(1));
        }
        let read = match from {
            Some(IlvLoc::Span(o)) if o + PAGE_SIZE <= buf.len() => {
                st.carried.clear();
                st.carried.extend_from_slice(&buf[key_at..slot]);
                buf.copy_within(o..o + PAGE_SIZE, key_at);
                0
            }
            _ if held => {
                // The key page and the carried page trade places.
                buf[key_at..slot].swap_with_slice(&mut st.carried);
                0
            }
            _ => {
                st.carried.clear();
                st.carried.extend_from_slice(&buf[key_at..slot]);
                // The carried-page buffer holds the key page before the
                // read, which may fail: it names no page.
                st.carried_lp = None;
                t.file
                    .read_exact_at(u64::from(base) * PAGE_SIZE as u64, &mut buf[key_at..slot])?;
                count_carried_apart();
                count_scan(
                    self.stats.as_deref(),
                    self.input,
                    ReadCounter::CarriedApart,
                    1,
                );
                1
            }
        };
        // The carried-page buffer now holds a key page.
        st.carried_lp = None;
        st.moved = Some((base, key_at));
        self.cur_at = MOVED_KEY;
        Ok(read)
    }

    /// IL6/IL7 (design 06 §I.3.2): ILV group `g` through a cache. With its
    /// key page cached, each covered page comes from the memo (L2 c) or the
    /// cache (L2 b); when one is missing, a forward user scan loads the
    /// group by `fill_ck`, and any other read loads it as a miss does. A
    /// miss: the group from the read-ahead buffer (read first if it does
    /// not hold it), its key page verified and admitted `Normal`
    /// ([`Table2Iter::fill`]), then its covered pages
    /// ([`Table2Iter::ilv_cached_span`]).
    fn load_cached_ilv(&mut self, g: &GroupLoc) -> Result<()> {
        let id = lent(&self.table).footer.object_id;
        self.runs.clear();
        if let Some(st) = self.ilv.as_deref_mut() {
            st.holes = 0;
        }
        let Some(cache) = lent_cache(&mut self.cache) else {
            return Err(corrupt("no cache"));
        };
        if let Some(kp) = cache.get(id, g.page, PageClass::Key) {
            if kp.meta.is_none() {
                return Err(corrupt("the cache returned a run page for a key page"));
            }
            self.key = Some(kp);
            let missing = self.ilv_gather(g)?;
            if missing == 0 {
                return Ok(());
            }
            if self.adaptive && !self.rev && self.shell.is_none() && !self.in_span(g.ordinal) {
                return self.fill_ck(g, missing);
            }
            self.runs.clear();
        }
        self.fill(g.ordinal)?;
        self.ilv_cached_span(g)
    }

    /// IL6 (§I.3.2): the cached key page's covered pages into `runs`, each
    /// from the memo (its first and last pages, L2 c) or the cache (L2 b),
    /// and a placeholder (the key page's frame) for each the cache lacks:
    /// their mask. The memo is set when none is missing.
    fn ilv_gather(&mut self, g: &GroupLoc) -> Result<u64> {
        let t = lent(&self.table);
        let (k, id, gp) = (t.kernels, t.footer.object_id, t.footer.group_pages);
        let kp = self.key.clone().ok_or_else(|| corrupt("no key page"))?;
        let v = kp
            .view(k)
            .ok_or_else(|| corrupt("a run page cached as a key page"))?;
        let Some(r) = v.ilv() else {
            return Ok(0);
        };
        let mut want = [(0u32, 0u64); MAX_RUN_PAGES];
        let covered = ilv_want(&v, r.covered, gp, &mut want)?;
        let mut missing = 0u64;
        for (j, &(lp, h)) in want.iter().enumerate().take(covered) {
            if j == 0 || j + 1 == covered {
                if let Some(f) = self.memo_of(lp, h).and_then(|m| m.frame.clone()) {
                    self.runs.push(f);
                    count_scan(
                        self.stats.as_deref(),
                        self.input,
                        ReadCounter::MemoReuses,
                        1,
                    );
                    continue;
                }
                self.memo_check_disagree(g.page, j, lp, h)?;
            }
            let Some(cache) = lent_cache(&mut self.cache) else {
                return Err(corrupt("no cache"));
            };
            match cache.get(id, lp, PageClass::Run) {
                Some(p) => self.runs.push(run_hit(p)?),
                None => {
                    self.runs.push(Arc::clone(&kp));
                    missing |= 1 << j;
                }
            }
        }
        if missing == 0 {
            self.set_memo(&want[..covered], 0);
        }
        Ok(missing)
    }

    /// IL6 (§I.3.2; L1, L2 a and c): through a cache, once a miss loaded
    /// group `g`'s key page from the read-ahead buffer, its covered pages
    /// into `runs`: the memo's frame for its first or last page (no second
    /// copy, no second admission); else the page from the buffer, or, for
    /// a carried page the buffer does not hold, from the cache or read
    /// apart (one page, counted); each page not from the memo or the cache
    /// hashed against the key page's `rhash[j]` (L2 a) and copied once into
    /// a frame. Once every page passed, the new frames are admitted `Low`
    /// (§I.3.3).
    fn ilv_cached_span(&mut self, g: &GroupLoc) -> Result<()> {
        let t = lent(&self.table);
        let (k, id, gp) = (t.kernels, t.footer.object_id, t.footer.group_pages);
        self.runs.clear();
        let kp = self.key.clone().ok_or_else(|| corrupt("no key page"))?;
        let v = kp
            .view(k)
            .ok_or_else(|| corrupt("a run page cached as a key page"))?;
        let Some(r) = v.ilv() else {
            return Ok(());
        };
        let mut want = [(0u32, 0u64); MAX_RUN_PAGES];
        let covered = ilv_want(&v, r.covered, gp, &mut want)?;
        let mut fresh = 0u64;
        for (j, &(lp, h)) in want.iter().enumerate().take(covered) {
            if j == 0 || j + 1 == covered {
                if let Some(f) = self.memo_of(lp, h).and_then(|m| m.frame.clone()) {
                    self.runs.push(f);
                    count_scan(
                        self.stats.as_deref(),
                        self.input,
                        ReadCounter::MemoReuses,
                        1,
                    );
                    continue;
                }
                self.memo_check_disagree(g.page, j, lp, h)?;
            }
            let span_pages = self.ilv.as_deref().map_or((0, 0), |st| st.span_pages);
            let frame = match ilv_loc_of(span_pages, None, None, lp) {
                Some(IlvLoc::Span(at)) => {
                    let page = self
                        .span
                        .as_deref()
                        .and_then(|b| page_at(b, at))
                        .ok_or_else(|| corrupt("a value page not read"))?;
                    if !ilv_page_ok(k, page, h) {
                        return Err(self.ilv_mismatch(g.page, j, lp, h));
                    }
                    count_check();
                    fresh |= 1 << j;
                    let arena = self
                        .cache
                        .as_ref()
                        .and_then(|m| <M as std::borrow::Borrow<C>>::borrow(m).frames());
                    CachedPage::copied(None, page, arena)
                }
                _ if j == 0 && r.head > 0 => {
                    let Some(cache) = lent_cache(&mut self.cache) else {
                        return Err(corrupt("no cache"));
                    };
                    match cache.get(id, lp, PageClass::Run) {
                        Some(p) => run_hit(p)?,
                        None => {
                            let mut sc = ReadScratch::new();
                            let mut rp =
                                sc.read_frame(&*lent(&self.table).file, lp, cache.frames())?;
                            count_carried_apart();
                            count_scan(
                                self.stats.as_deref(),
                                self.input,
                                ReadCounter::CarriedApart,
                                1,
                            );
                            if !ilv_page_ok(k, rp.bytes(), h) {
                                recycle(rp);
                                return Err(self.ilv_mismatch(g.page, j, lp, h));
                            }
                            count_check();
                            sc.before_admit(&mut rp);
                            fresh |= 1 << j;
                            rp
                        }
                    }
                }
                _ => {
                    return Err(corrupt(format!(
                        "group at {}: covered page {j} not read",
                        g.page
                    )));
                }
            };
            self.runs.push(frame);
        }
        if let Some(cache) = lent_cache(&mut self.cache) {
            let mut m = fresh;
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                m &= m - 1;
                if let (Some(rp), Some(&(lp, _))) = (self.runs.get(j), want.get(j)) {
                    // A value page of a group a scan loaded (§I.3.3).
                    admit(cache, id, lp, PageClass::Run, Arc::clone(rp), Priority::Low);
                }
            }
        }
        self.set_memo(&want[..covered], 0);
        Ok(())
    }

    /// IL7 (design 06 §I.3.2 `fill_ck`): a forward user scan through a
    /// cache loads group `g` (not in the read-ahead buffer), whose key page
    /// the cache holds but not the covered pages `missing` (`runs` holds
    /// the others, and placeholders for these). The entries the scan will
    /// read here are known before any read: from the seek's entry (else
    /// entry 0) on, at most the hinted scan's remaining count plus one (the
    /// merge's peek); every one with no hint. When the cache holds every
    /// page they need, nothing is read. Otherwise one forward read starts
    /// at the first missing page they need and ends where a span read
    /// would end ([`Table2Iter::read_span`]): the key page, a carried page
    /// no needed entry touches and the pages of entries before the seek are
    /// not read. Each missing page the read holds is hashed (L2 a), copied
    /// into a frame and, once all passed, admitted `Low`; the others are
    /// holes (L4), filled when an entry touches them
    /// ([`Table2Iter::fill_holes`]).
    fn fill_ck(&mut self, g: &GroupLoc, missing: u64) -> Result<()> {
        count_scan(self.stats.as_deref(), self.input, ReadCounter::FillCk, 1);
        let t = lent(&self.table);
        let (k, id, gp) = (t.kernels, t.footer.object_id, t.footer.group_pages);
        let kp = self.key.clone().ok_or_else(|| corrupt("no key page"))?;
        let v = kp
            .view(k)
            .ok_or_else(|| corrupt("a run page cached as a key page"))?;
        let Some(r) = v.ilv() else {
            return Ok(());
        };
        let mut want = [(0u32, 0u64); MAX_RUN_PAGES];
        let covered = ilv_want(&v, r.covered, gp, &mut want)?;
        let n = v.len();
        let st = self
            .ilv
            .as_deref()
            .ok_or_else(|| corrupt("an ILV group on a runs iterator"))?;
        let s = if st.seek_pending {
            v.seek(&st.seek_key)
        } else {
            0
        };
        let left = match self.limit {
            Some(l) if !self.spent => l.saturating_sub(self.yielded),
            _ => u64::MAX,
        };
        let cnt = usize::try_from(left.saturating_add(1)).unwrap_or(usize::MAX);
        let mut need = 0u64;
        for i in s..n.min(s.saturating_add(cnt)) {
            if let ValueLoc::Run { start, end } = v.value(i) {
                let sp = IlvSpan::of(&v, start, end)?;
                for j in sp.j0..=sp.j1 {
                    need |= 1u64 << j;
                }
            }
        }
        let mut holes = missing;
        let needed = need & missing;
        if needed == 0 {
            count_scan(
                self.stats.as_deref(),
                self.input,
                ReadCounter::FillCkEmpty,
                1,
            );
        }
        if needed != 0 {
            let at = want[needed.trailing_zeros() as usize].0;
            if let Some(st) = self.ilv.as_deref_mut() {
                st.span_start_at = Some(at);
            }
            let read = self.read_span(g.ordinal);
            if let Some(st) = self.ilv.as_deref_mut() {
                st.span_start_at = None;
            }
            read?;
            let span_pages = self.ilv.as_deref().map_or((0, 0), |st| st.span_pages);
            if self.span_first > g.page {
                // The read does not hold the key page: the group is not one
                // it holds whole, so a later load of it comes here again.
                self.span_ords.0 = self.span_ords.0.max(g.ordinal.saturating_add(1));
            }
            let mut fresh = 0u64;
            {
                let arena = self
                    .cache
                    .as_ref()
                    .and_then(|m| <M as std::borrow::Borrow<C>>::borrow(m).frames());
                for (j, &(lp, h)) in want.iter().enumerate().take(covered) {
                    if missing >> j & 1 == 0 {
                        continue;
                    }
                    let Some(IlvLoc::Span(at)) = ilv_loc_of(span_pages, None, None, lp) else {
                        continue;
                    };
                    let page = self
                        .span
                        .as_deref()
                        .and_then(|b| page_at(b, at))
                        .ok_or_else(|| corrupt("a value page not read"))?;
                    if !ilv_page_ok(k, page, h) {
                        return Err(self.ilv_mismatch(g.page, j, lp, h));
                    }
                    count_check();
                    let f = CachedPage::copied(None, page, arena);
                    *self
                        .runs
                        .get_mut(j)
                        .ok_or_else(|| corrupt("a covered page past the group's"))? = f;
                    fresh |= 1 << j;
                }
            }
            holes &= !fresh;
            if let Some(cache) = lent_cache(&mut self.cache) {
                let mut m = fresh;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if let (Some(rp), Some(&(lp, _))) = (self.runs.get(j), want.get(j)) {
                        // A value page of a group a scan loaded (§I.3.3).
                        admit(cache, id, lp, PageClass::Run, Arc::clone(rp), Priority::Low);
                    }
                }
            }
        }
        if let Some(st) = self.ilv.as_deref_mut() {
            st.holes = holes;
        }
        self.set_memo(&want[..covered], holes);
        Ok(())
    }

    /// IL7 (design 06 §I.3.2 `fill_holes`, L4): before entry `i` of the
    /// loaded group (`meta`) is lent, each hole its value touches is taken
    /// from the cache, or read on its own (one page), hashed against the key
    /// page's `rhash[j]` (L2 a) and admitted `Low`; then its bit is cleared.
    fn fill_holes(&mut self, meta: &FullMeta, i: usize) -> Result<()> {
        let t = lent(&self.table);
        let (k, id, gp) = (t.kernels, t.footer.object_id, t.footer.group_pages);
        let kp = self.key.clone().ok_or_else(|| corrupt("no key page"))?;
        let v = KeyPageView::attach_full(kp.bytes(), k, meta);
        if i >= v.len() {
            return Ok(());
        }
        let ValueLoc::Run { start, end } = v.value(i) else {
            return Ok(());
        };
        let sp = IlvSpan::of(&v, start, end)?;
        for j in sp.j0..=sp.j1 {
            if self.ilv.as_deref().is_none_or(|st| st.holes >> j & 1 == 0) {
                continue;
            }
            let lp = v
                .covered_page(j)
                .filter(|&lp| lp < gp)
                .ok_or_else(|| corrupt("a covered page past the group region"))?;
            let want = v
                .covered_hash(j)
                .ok_or_else(|| corrupt("a covered page with no rhash entry"))?;
            let Some(cache) = lent_cache(&mut self.cache) else {
                return Err(corrupt("no cache"));
            };
            let frame = match cache.get(id, lp, PageClass::Run) {
                Some(p) => run_hit(p)?,
                None => {
                    let mut sc = ReadScratch::new();
                    let mut rp = sc.read_frame(&*lent(&self.table).file, lp, cache.frames())?;
                    if !ilv_page_ok(k, rp.bytes(), want) {
                        recycle(rp);
                        return Err(corrupt(format!(
                            "value page {lp} does not match rhash[{j}] of the key page at {}",
                            v.page_no()
                        )));
                    }
                    count_check();
                    sc.before_admit(&mut rp);
                    count_scan(
                        self.stats.as_deref(),
                        self.input,
                        ReadCounter::HolesFilled,
                        1,
                    );
                    // A hole filled on demand (§I.3.3).
                    admit(
                        cache,
                        id,
                        lp,
                        PageClass::Run,
                        Arc::clone(&rp),
                        Priority::Low,
                    );
                    rp
                }
            };
            *self
                .runs
                .get_mut(j as usize)
                .ok_or_else(|| corrupt("a hole past the group's covered pages"))? = frame;
            if let Some(st) = self.ilv.as_deref_mut() {
                st.holes &= !(1u64 << j);
            }
        }
        Ok(())
    }

    /// IL7 (ruling 6): a `prev` on a group `fill_ck` loaded with holes
    /// reloads it as a reverse miss (the normal reverse path, which leaves
    /// no hole), keeping the position. Out of line (IL5-IL8 review round 1,
    /// ruling 3 b): `prev` reaches it only on such a group.
    #[cold]
    #[inline(never)]
    fn reload_holes_back(&mut self) -> Result<()> {
        if self.cache.is_none() {
            return Ok(());
        }
        let Some(cur) = self.next_ord.checked_sub(1) else {
            return Ok(());
        };
        let pos = self.pos;
        self.rev = true;
        self.load_back(cur, None)?;
        self.pos = pos.min(self.pos);
        Ok(())
    }

    /// IL4 (design 06 §I.3.2, §I.5.1): I6 and I7 as a forward walk loads
    /// group `ord` (`in_seq`: right after the group before it). A range
    /// that continues a page (`head > 0`) starts exactly where the range
    /// before ended, mid-page (I6); a range that starts fresh leaves the
    /// page the range before ended in zero past its end (I7). Checked
    /// where the walk knows the range before: from the table's first key
    /// page on, in sequence.
    fn ilv_walk_step(&mut self, ord: u32, in_seq: bool, meta: &FullMeta) -> Result<()> {
        if !in_seq
            || self
                .ilv_walk_ord
                .is_none_or(|o| o.checked_add(1) != Some(ord))
        {
            self.ilv_walk = if ord == 0 { Some(None) } else { None };
        }
        self.ilv_walk_ord = Some(ord);
        let t = lent(&self.table);
        let range = {
            let page = loaded_key_page(
                self.cache.is_some(),
                &self.key,
                &self.span,
                self.cur_at,
                &self.ilv,
            )?;
            let v = KeyPageView::attach_full(page, t.kernels, meta);
            v.ilv().map(|r| {
                let covered = r.covered.max(1);
                let last = v.covered_page(covered - 1).unwrap_or(u32::MAX);
                let end = usize::from(r.head) + v.run_len() as usize;
                (
                    r.base,
                    usize::from(r.head),
                    last,
                    end - (covered as usize - 1) * PAGE_SIZE,
                )
            })
        };
        let Some((base, head, last, off)) = range else {
            return Ok(());
        };
        if let Some(prev) = self.ilv_walk {
            if head > 0 {
                let ok = prev.is_some_and(|e| e.page == base && e.off == head && e.off < PAGE_SIZE);
                if !ok {
                    self.ilv_walk = None;
                    return Err(corrupt(format!(
                        "I6: the range at key page ordinal {ord} does not continue the stream                          where the range before ended"
                    )));
                }
            } else if let Some(e) = prev
                && e.off < PAGE_SIZE
                && !e.pad_zero
            {
                self.ilv_walk = None;
                return Err(corrupt(format!(
                    "I7: value page {} is not zero past the stream's end",
                    e.page
                )));
            }
        }
        let k = t.kernels;
        // The range's last covered page, where the group holds it.
        let tail: Option<&[u8]> = if self.cache.is_some() {
            self.runs.last().map(|p| p.bytes().as_slice())
        } else {
            self.ilv_loc(last)
                .and_then(|l| self.ilv_page(l))
                .map(|p| p.as_slice())
        };
        let pad_zero = zero(
            k,
            tail.and_then(|b| b.get(off.min(PAGE_SIZE)..))
                .unwrap_or_default(),
        );
        // From here on the walk knows the range before.
        self.ilv_walk = Some(Some(IlvEnd {
            page: last,
            off,
            pad_zero,
        }));
        Ok(())
    }

    /// IL4 (I7): at the end of a forward walk, the stream's last page is
    /// zero past the last range's end.
    fn ilv_walk_end(&mut self) -> Result<()> {
        if let Some(Some(e)) = self.ilv_walk.take()
            && e.off < PAGE_SIZE
            && !e.pad_zero
        {
            return Err(corrupt(format!(
                "I7: value page {} is not zero past the stream's end",
                e.page
            )));
        }
        Ok(())
    }

    // ─────────────────────────── reverse (slice 048b, R4) ───────────────────────────
    //
    // The position is the forward one read the other way: the loaded group
    // (`next_ord - 1`) and `pos`, the index of the entry after the one
    // `prev` returns next. A reverse seek loads the group holding its
    // target and sets `pos` past it; `prev` returns entry `pos - 1` and,
    // at `pos == 0`, steps to the group before (`back`), checking the pair
    // across the boundary with the forward step's rules, mirrored.

    /// Slice 048b: the previous entry, or `None` before the first.
    pub fn prev(&mut self) -> Result<Option<EntryRef<'_>>> {
        self.lent = None;
        let mut meta = loop {
            let Some(meta) = self.meta else {
                return Ok(None);
            };
            if self.pos > 0 {
                break meta;
            }
            if !self.back()? {
                return Ok(None);
            }
        };
        // IL7 (ruling 6): a group `fill_ck` left holes in is loaded again
        // as a reverse miss before `prev` lends from it. Not at a group
        // boundary (IL5-IL8 review round 1, ruling 3 b): a `prev` right
        // after a forward `fill_ck` load lends from that same group with no
        // `back`, so the test stays here, on the boxed state a runs table
        // lacks, with the reload out of line.
        if let Some(st) = self.ilv.as_deref()
            && st.holes != 0
        {
            self.reload_holes_back()?;
            meta = match self.meta {
                Some(m) if self.pos > 0 => m,
                _ => return Err(corrupt("a reloaded group lost its position")),
            };
        }
        self.pos -= 1;
        self.entry_at(meta, self.pos)
    }

    /// Slice 048b: positions after the last entry whose user key is
    /// `<= key`, so that [`Table2Iter::prev`] returns it. Reads the group
    /// holding that entry, and the groups after it only while the key's
    /// versions continue into them (`CONT_NEXT`).
    pub fn seek_for_prev(&mut self, key: &[u8]) -> Result<()> {
        self.seek_back(Some(key), true)
    }

    /// Slice 048b: positions after the table's last entry.
    pub fn seek_to_last(&mut self) -> Result<()> {
        self.seek_back(None, true)
    }

    /// Slice 048b: positions after the last entry whose user key is
    /// `< key` (a merge's direction switch: every version of `key` is
    /// passed). Reads the group where `key` would start, and none after.
    pub(crate) fn seek_before(&mut self, key: &[u8]) -> Result<()> {
        self.seek_back(Some(key), false)
    }

    /// Slice 048b: positions after the table's last entry without
    /// restarting the read size: a level's reverse walk entering the table
    /// before the one it finished, whose read-ahead state it was handed
    /// (R2, "as forward": [`Table2Iter::with_read_ahead`]).
    pub(crate) fn seek_end(&mut self) -> Result<()> {
        self.rev = true;
        self.meta = None;
        self.prev_cont_next = None;
        if lent(&self.table).is_shell() {
            return self.shell_seek_back(None, true, false);
        }
        let n = lent(&self.table).footer.key_pages;
        match n.checked_sub(1) {
            Some(last) => self.load_back(last, None),
            None => Ok(()),
        }
    }

    /// Slice 048b (R5, ruling R6): a direction switch restarts the read
    /// size at one group (or a hinted scan's hint).
    pub(crate) fn restart_read_ahead(&mut self) {
        self.ra_groups = self.initial_groups();
    }

    /// The reverse seeks: `key` `None` is the table's end; `incl` takes
    /// the entries whose user key equals `key` (`seek_for_prev`) or not
    /// (`seek_before`). A seek outside the read-ahead span starts the read
    /// size again, as forward.
    fn seek_back(&mut self, key: Option<&[u8]>, incl: bool) -> Result<()> {
        self.rev = true;
        self.meta = None;
        self.prev_cont_next = None;
        if lent(&self.table).is_shell() {
            return self.shell_seek_back(key, incl, true);
        }
        let t = lent(&self.table);
        let (k, n) = (t.kernels, t.footer.key_pages);
        // The first group whose last user key is `>= key`: every entry
        // `<= key` (`< key`) is in it or before it, but for versions of
        // `key` continuing past it.
        let ord = match key {
            Some(key) => u32::try_from(t.fence.index().search_seek(&t.level0, key, k))
                .unwrap_or(u32::MAX)
                .min(n),
            None => n,
        };
        let (ord, key) = if ord >= n {
            // Past the last group's last key: the table's end.
            match n.checked_sub(1) {
                Some(last) => (last, None),
                None => return Ok(()),
            }
        } else {
            (ord, key)
        };
        if !self.in_span(ord) {
            self.ra_groups = self.initial_groups();
        }
        self.load_back(ord, None)?;
        match key {
            Some(key) => self.settle_back(key, incl),
            None => Ok(()),
        }
    }

    /// After a reverse seek loaded the group the fence gave for `key`
    /// (with `pos` at its end): `pos` past the last entry whose user key
    /// is `<= key` (`incl`) or `< key`. With `incl`, while the loaded
    /// group ends on `key` and its `CONT_NEXT` is set, the key's versions
    /// go on into the next group: it is loaded too (in sequence, checked
    /// as forward), and so on until they end. An error ends the iteration
    /// with no group loaded, as [`Table2Iter::load_back`] and
    /// [`Table2Iter::back`] do: no later `prev` returns an entry of the
    /// group held before the error (review ruling 3).
    fn settle_back(&mut self, key: &[u8], incl: bool) -> Result<()> {
        let r = self.settle_back_inner(key, incl);
        if r.is_err() {
            self.meta = None;
            self.finish();
        }
        r
    }

    fn settle_back_inner(&mut self, key: &[u8], incl: bool) -> Result<()> {
        let k = lent(&self.table).kernels;
        loop {
            let Some(meta) = self.meta else {
                return Ok(());
            };
            let (pos, more) = {
                let v = KeyPageView::attach_full(self.key_bytes()?, k, &meta);
                if incl {
                    let p = v.seek_after(key);
                    (p, p == v.len() && v.cont_next())
                } else {
                    (v.seek(key), false)
                }
            };
            self.pos = pos;
            if !more {
                return Ok(());
            }
            // `CONT_NEXT` on the loaded group: the next one holds more
            // versions of `key`.
            if self.next_ord >= self.end_ord() && !self.cross()? {
                return Err(corrupt("CONT_NEXT on a table's last key page"));
            }
            self.load(self.next_ord)?;
        }
    }

    /// Loads group `ord` for a reverse walk, with `pos` past its last
    /// entry. `cont_prev`: the `CONT_PREV` of the group after it, which
    /// the walk just left, and which this group's `CONT_NEXT` must equal
    /// (D04 §1.8, the forward step's rule mirrored). An error ends the
    /// iteration.
    fn load_back(&mut self, ord: u32, cont_prev: Option<bool>) -> Result<()> {
        let r = self.load_back_inner(ord, cont_prev);
        if r.is_err() {
            self.meta = None;
            self.finish();
        }
        r
    }

    fn load_back_inner(&mut self, ord: u32, cont_prev: Option<bool>) -> Result<()> {
        let k = lent(&self.table).kernels;
        // IL4: a walk that goes back no longer knows the range before.
        self.ilv_walk = None;
        self.ilv_walk_ord = None;
        let (g, meta) = self.load_group(ord)?;
        let (cont_next, len) = {
            let v = KeyPageView::attach_full(self.key_bytes()?, k, &meta);
            (v.cont_next(), v.len())
        };
        if let Some(cp) = cont_prev
            && cp != cont_next
            && !planted(Canary::RevSkipsContCheck)
        {
            return Err(corrupt(format!(
                "key page at {}: CONT_NEXT disagrees with the next key page's CONT_PREV",
                g.page
            )));
        }
        // In sequence for a forward step from here, too.
        self.prev_cont_next = Some(cont_next);
        self.pos = len;
        self.meta = Some(meta);
        self.next_ord = ord + 1;
        Ok(())
    }

    /// At entry 0 of the loaded group: loads the group before it, with
    /// `pos` past its last entry; `false` at the table's first group. The
    /// pair across the boundary is checked as the forward step from that
    /// group to this one checks it: `order_across` of this group's first
    /// entry against the one before's last (its level 0 separator), here,
    /// before this group is let go; `CONT_NEXT` there equal to `CONT_PREV`
    /// here, once it is loaded ([`Table2Iter::load_back`]). The one
    /// before's last entry against its separator is checked when it is
    /// verified (`check_against_level0`), as forward. An error ends the
    /// iteration.
    fn back(&mut self) -> Result<bool> {
        let r = self.back_inner();
        if r.is_err() {
            self.meta = None;
            self.finish();
        }
        r
    }

    fn back_inner(&mut self) -> Result<bool> {
        let Some(meta) = self.meta else {
            return Ok(false);
        };
        let Some(cur) = self.next_ord.checked_sub(1) else {
            return Err(corrupt("no group loaded"));
        };
        let shell = self.shell.is_some();
        let before = if shell {
            let base = self.shell.as_ref().map_or(0, |c| c.base);
            if cur > base {
                cur - 1
            } else {
                // The held index page's first group: its last group is
                // the one before, on the index page before it.
                if !self.cross_back()? {
                    return Ok(false);
                }
                match self.shell.as_ref().map(|c| c.end()) {
                    Some(e) if e > 0 => e - 1,
                    _ => return Err(corrupt("an index page with no entries")),
                }
            }
        } else {
            match cur.checked_sub(1) {
                Some(b) => b,
                None => return Ok(false),
            }
        };
        let t = lent(&self.table);
        let k = t.kernels;
        let cont_prev = {
            let v = KeyPageView::attach_full(self.key_bytes()?, k, &meta);
            let ok = match &self.shell {
                Some(c) => {
                    let page = c
                        .page
                        .as_ref()
                        .ok_or_else(|| corrupt("the scan is past the end"))?;
                    let lv = page
                        .view(k)
                        .ok_or_else(|| corrupt("an index page with no layout"))?;
                    let j = before
                        .checked_sub(c.base)
                        .map(|j| j as usize)
                        .filter(|&j| j < lv.len())
                        .ok_or_else(|| corrupt("a key page past the held index page"))?;
                    order_across(
                        v.key_ref(0).cmp_with(&lv.key_ref(j), k),
                        lv.seq_at(j),
                        v.seq_at(0),
                        v.cont_prev(),
                    )
                }
                None => {
                    let (pk, ps) = t
                        .group_last(before)
                        .ok_or_else(|| corrupt("no key page before"))?;
                    order_across(v.cmp_key(0, pk), ps, v.seq_at(0), v.cont_prev())
                }
            };
            if !ok {
                return Err(corrupt(format!(
                    "key page at {}: out of internal order with the previous key page",
                    v.page_no()
                )));
            }
            v.cont_prev()
        };
        self.load_back(before, Some(cont_prev))?;
        if cont_prev && planted(Canary::RevIgnoresContPrev) {
            // The canary: the key that continued into the group just left
            // is taken as decided there; its newer versions here are
            // skipped.
            if let Some(meta) = self.meta {
                let p = {
                    let v = KeyPageView::attach_full(self.key_bytes()?, k, &meta);
                    let mut e = scratch_entry();
                    v.entry_into(v.len().saturating_sub(1), &mut e);
                    v.seek(&e.key)
                };
                self.pos = p;
            }
        }
        Ok(true)
    }

    /// Reads, on a miss at group `ord` in a reverse walk, the whole groups
    /// that end at it: `[ord - n + 1, ord]` as one ascending `read_block`,
    /// `n` at most `ra_groups` when adaptive (which then doubles, up to
    /// [`READAHEAD_PAGES`]), and the groups below `ord` only while the read
    /// stays within `max_pages` (group `ord` itself is read whole). The
    /// mirror of [`Table2Iter::read_span`] (slice 041; R4), so reverse
    /// reads go at descending offsets. A reverse reader has no limit hint:
    /// `limit` sizes forward scans only. On a shell the read stays within
    /// the held index page's groups.
    fn read_span_rev(&mut self, ord: u32) -> Result<()> {
        let g = self.loc(ord)?;
        let first_ord = self.shell.as_ref().map_or(0, |c| c.base);
        let limit = if self.adaptive {
            self.ra_groups
        } else {
            u64::MAX
        };
        let end = u64::from(g.page) + 1 + u64::from(g.run);
        let ilv = lent(&self.table).is_ilv();
        // IL6 (design 06 §I.3.2): on an ILV table a span starts at its first
        // group's carried page (level 0's walk), which counts toward the
        // read's pages.
        let carried_of = |it: &Self, o: u32, page: u32| {
            u64::from(if ilv {
                it.walk_carried(o).filter(|&c| c < page).unwrap_or(page)
            } else {
                page
            })
        };
        let mut start = u64::from(g.page);
        let (mut o, mut count) = (ord, 1u64);
        while count < limit && o > first_ord {
            let go = self.loc(o - 1)?;
            let gstart = u64::from(go.page);
            let cstart = carried_of(self, o - 1, go.page);
            // Level 0 tiles the group region (checked at open): group
            // `o - 1` ends where group `o` starts.
            if end.saturating_sub(cstart) > self.max_pages || gstart >= start {
                break;
            }
            start = gstart;
            o -= 1;
            count += 1;
        }
        // IL5-IL8 review round 1 (ruling 1): the lowest group's carried
        // page counts toward the cap too. A span that passes it only
        // through that page starts at the lowest group's key page; the
        // carried page is fetched apart by the group's load.
        let lowest = carried_of(self, o, u32::try_from(start).unwrap_or(u32::MAX)).min(start);
        let start = if end.saturating_sub(lowest) > self.max_pages {
            start
        } else {
            lowest
        };
        let t = lent(&self.table);
        self.span_ords = (0, 0);
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (0, 0);
            st.ilv_gen += 1;
        }
        let spare = self.span.take();
        let buf = t.file.read_block(
            start * PAGE_SIZE as u64,
            ((end - start) as usize) * PAGE_SIZE,
            spare,
        )?;
        self.span = Some(buf);
        self.span_first = u32::try_from(start).map_err(|_| corrupt("a key page past 2^32"))?;
        let last = u32::try_from(end).map_err(|_| corrupt("a key page past 2^32"))?;
        if let Some(st) = self.ilv.as_deref_mut() {
            st.span_pages = (self.span_first, last);
        }
        self.span_ords = (o, ord + 1);
        if self.adaptive {
            self.ra_groups = (self.ra_groups * 2).min(READAHEAD_PAGES);
        }
        Ok(())
    }

    /// Slice 048b on a shell: a reverse seek. The descent by user key
    /// (as forward) lands on the first level 0 entry whose separator's
    /// key is `>= key`, which [`Table2Iter::seek_back`]'s rule then uses;
    /// the table's end descends by the root's last separator, in key and
    /// seq, to the last group. `seek`: a seek (the read size starts again
    /// outside the span), not a level's entry into the table
    /// ([`Table2Iter::seek_end`]).
    fn shell_seek_back(&mut self, key: Option<&[u8]>, incl: bool, seek: bool) -> Result<()> {
        let t = lent(&self.table);
        let Some(sh) = t.shell() else {
            return Err(corrupt("a shell seek on a Full table"));
        };
        let k = t.kernels;
        // The read-ahead's ordinals start again: nothing in it is reused.
        self.span_ords = (0, 0);
        if seek {
            self.ra_groups = self.initial_groups();
        }
        let c = self
            .shell
            .get_or_insert_with(|| Box::new(ShellCursor::new()));
        let mut sc = ReadScratch::new();
        let mut fresh = Fresh::new();
        let id = t.footer.object_id;
        // The table's end: the root's last separator, as the target.
        let last = match key {
            Some(_) => None,
            None => {
                // Slice 049a: an entry-free table ends where it starts.
                let Some(root) = sh.root.as_ref() else {
                    c.finish();
                    self.next_ord = 0;
                    return Ok(());
                };
                let v = root
                    .view(k)
                    .ok_or_else(|| corrupt("an index page with no layout"))?;
                let n = v
                    .len()
                    .checked_sub(1)
                    .ok_or_else(|| corrupt("an empty root index page"))?;
                v.entry_into(n, &mut self.entry);
                Some(v.seq_at(n))
            }
        };
        let target: &[u8] = match key {
            Some(key) => key,
            None => &self.entry.key,
        };
        let r = match lent_cache(&mut self.cache) {
            Some(cache) => {
                let r = t.shell_descend(sh, target, last, cache, &mut sc, &mut fresh);
                if r.is_ok() {
                    fresh.admit(cache, id);
                }
                r
            }
            None => t.shell_descend(sh, target, last, &mut NoCache, &mut sc, &mut fresh),
        };
        fresh.discard();
        let at = match r {
            Ok(Some(at)) => Some(at),
            Ok(None) => None,
            Err(e) => {
                c.finish();
                self.next_ord = 0;
                return Err(e);
            }
        };
        let (ord, key) = match at {
            Some(at) => {
                let ord = at.i as u32;
                if let Err(e) = c.hold(at.page.into_arc(), 0, k) {
                    c.finish();
                    self.next_ord = 0;
                    return Err(e);
                }
                (ord, key)
            }
            None if key.is_some() => {
                // Past the root's last separator: every entry is `<=
                // key`; the table's end.
                c.finish();
                self.next_ord = 0;
                return self.shell_seek_back(None, incl, false);
            }
            None => {
                c.finish();
                self.next_ord = 0;
                return Err(corrupt("the root's last separator not found"));
            }
        };
        self.load_back(ord, None)?;
        match key {
            Some(key) => self.settle_back(key, incl),
            None => Ok(()),
        }
    }

    /// Slice 048b (B4 mirrored): on a shell whose held index page's first
    /// group the reverse walk left, holds the index page before it: the
    /// logical page before, read through the cache and verified at level
    /// 0. The held page's first entry must follow the one before's last
    /// by `order_across`, with `CONT_PREV` here equal to its `CONT_NEXT`,
    /// and the one before must end where the held page's `aux` starts.
    /// `false` at the table's first key page (`aux` 0). The read-ahead
    /// span is forgotten (its ordinals were the held page's).
    fn cross_back(&mut self) -> Result<bool> {
        let t = lent(&self.table);
        let k = t.kernels;
        let (Some(sh), Some(c)) = (t.shell(), self.shell.as_mut()) else {
            return Ok(false);
        };
        let Some(page) = c.page.clone() else {
            return Ok(false);
        };
        let (no, aux) = {
            let v = page
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            (v.page_no(), v.aux())
        };
        if aux == 0 {
            return Ok(false);
        }
        let no = no
            .checked_sub(1)
            .ok_or_else(|| corrupt("index level 0 before page 0"))?;
        // B4 mirrored, checked before anything read here is admitted (as
        // `shell_advance` does forward, slice 050's `Fresh` contract): the
        // held page's first entry follows the one before's last by
        // `order_across`, with `CONT_PREV` here equal to its `CONT_NEXT`,
        // and the one before ends where the held page's `aux` starts. A
        // page that fails is dropped here and recycled by `discard`.
        let check = |before: Arc<CachedPage>| -> Result<Arc<CachedPage>> {
            let v = page
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            let pv = before
                .view(k)
                .ok_or_else(|| corrupt("an index page with no layout"))?;
            let last = pv
                .len()
                .checked_sub(1)
                .ok_or_else(|| corrupt("an index page with no entries"))?;
            if !planted(Canary::SuccessorSkipsOrder)
                && (pv.cont_next() != v.cont_prev()
                    || !order_across(
                        v.key_ref(0).cmp_with(&pv.key_ref(last), k),
                        pv.seq_at(last),
                        v.seq_at(0),
                        v.cont_prev(),
                    ))
            {
                return Err(corrupt(format!(
                    "index level 0 page {}: out of order with the page before",
                    v.page_no()
                )));
            }
            let end = u64::from(pv.aux()) + pv.len() as u64 + sum_runs(pv.vheap(), pv.len());
            if end != u64::from(aux) {
                return Err(corrupt(format!(
                    "index level 0 page {}: aux is not where the page before ended",
                    v.page_no()
                )));
            }
            Ok(before)
        };
        let mut sc = ReadScratch::new();
        let mut fresh = Fresh::new();
        let id = t.footer.object_id;
        let r = match lent_cache(&mut self.cache) {
            Some(cache) => {
                let r = t
                    .index_page(sh, no, 0, cache, &mut sc, &mut fresh)
                    .and_then(check);
                if r.is_ok() {
                    fresh.admit(cache, id);
                }
                r
            }
            None => t
                .index_page(sh, no, 0, &mut NoCache, &mut sc, &mut fresh)
                .and_then(check),
        };
        fresh.discard();
        let before = r?;
        c.hold(before, 0, k)?;
        self.span_ords = (0, 0);
        Ok(true)
    }

    /// Entry `i` of the loaded group (`meta`), its value lent from the
    /// group's pages or copied into `value`: the decode `next` and `prev`
    /// share.
    #[inline(always)]
    fn entry_at(&mut self, meta: FullMeta, i: usize) -> Result<Option<EntryRef<'_>>> {
        let t = lent(&self.table);
        let cached = self.cache.is_some();
        let dict;
        let src = {
            // A runs table's key page is where `fast_key_page` looks; an
            // ILV group's moved key page only past it.
            let (page, moved) = match fast_key_page(cached, &self.key, &self.span, self.cur_at) {
                Some(p) => (p, false),
                None => (moved_key_page(&self.ilv)?, true),
            };
            let v = KeyPageView::attach_full(page, t.kernels, &meta);
            v.entry_into(i, &mut self.entry);
            // Slice CD (C10): a packed value's dictionary slot, read from
            // the trailer only for a packed kind.
            dict = if is_packed(self.entry.kind) {
                v.dict()
            } else {
                0
            };
            match self.entry.value {
                ValueLoc::None => Src::Empty,
                ValueLoc::Inline { start, end } if cached => Src::KeyPage(start, end),
                ValueLoc::Inline { start, end } if moved => Src::Carried(start, end),
                ValueLoc::Inline { start, end } => {
                    Src::Span(self.cur_at + start, self.cur_at + end)
                }
                // IL6: an ILV value, lent from where its covered pages lie.
                ValueLoc::Run { start, end } if t.is_ilv() => {
                    self.ilv_value(&meta, i, start, end)?
                }
                // The run pages follow the key page in the read-ahead.
                ValueLoc::Run { start, end } if !cached => Src::Span(
                    self.cur_at + PAGE_SIZE + start as usize,
                    self.cur_at + PAGE_SIZE + end as usize,
                ),
                ValueLoc::Run { start, end } => {
                    let (s, e) = (start as usize, end as usize);
                    let (j0, j1) = (s / PAGE_SIZE, e.saturating_sub(1) / PAGE_SIZE);
                    if j0 == j1 {
                        Src::RunPage(j0, s - j0 * PAGE_SIZE, e - j0 * PAGE_SIZE)
                    } else {
                        // Across run pages: stitched into `value`.
                        self.value.clear();
                        for j in j0..=j1 {
                            let lo = s.max(j * PAGE_SIZE) - j * PAGE_SIZE;
                            let hi = e.min((j + 1) * PAGE_SIZE) - j * PAGE_SIZE;
                            let piece = self
                                .runs
                                .get(j)
                                .and_then(|r| r.bytes().get(lo..hi))
                                .ok_or_else(|| corrupt("a run value past the group's run"))?;
                            self.value.extend_from_slice(piece);
                        }
                        Src::Owned
                    }
                }
                // Slice MEM-2: a compaction takes the reference
                // ([`Table2Iter::large_input`]).
                ValueLoc::Large(_) if self.input => Src::Empty,
                ValueLoc::Large(r) => {
                    if let Err(e) = t.read_large_into(&r, &mut self.value) {
                        self.meta = None;
                        self.finish();
                        return Err(e);
                    }
                    Src::Owned
                }
            }
        };
        if is_packed(self.entry.kind) {
            self.lent = Some(src);
        }
        let value = self.src_bytes(src)?;
        Ok(Some(EntryRef {
            key: &self.entry.key,
            seq: self.entry.seq,
            kind: self.entry.kind,
            value,
            dict,
        }))
    }

    /// The bytes `src` names in the iterator's buffers.
    #[inline(always)]
    fn src_bytes(&self, src: Src) -> Result<&[u8]> {
        Ok(match src {
            Src::Empty => &[],
            Src::Owned => &self.value,
            Src::Span(lo, hi) => self
                .span
                .as_deref()
                .and_then(|b| b.get(lo..hi))
                .ok_or_else(|| corrupt("a value past the group read"))?,
            Src::KeyPage(lo, hi) => self
                .key
                .as_ref()
                .and_then(|k| k.bytes().get(lo..hi))
                .ok_or_else(|| corrupt("an inline value past the page"))?,
            Src::RunPage(j, lo, hi) => self
                .runs
                .get(j)
                .and_then(|r| r.bytes().get(lo..hi))
                .ok_or_else(|| corrupt("a run value past the group's run"))?,
            Src::Carried(lo, hi) => self
                .ilv
                .as_deref()
                .and_then(|st| st.carried.get(lo..hi))
                .ok_or_else(|| corrupt("a value past its carried page"))?,
        })
    }

    /// Slice MEM-2: the large value of the entry a compaction input last
    /// yielded (with an empty `value`), where the table holds it; `None`
    /// for any other entry.
    pub(crate) fn large_input(&self) -> Result<Option<LargeInput>> {
        match &self.entry.value {
            ValueLoc::Large(r) if self.input => lent(&self.table).large_input(r).map(Some),
            _ => Ok(None),
        }
    }

    /// Slice OPT1 (speed item 1): the stored bytes of the packed entry
    /// last yielded, lent again from where they lie (the span buffer, a
    /// cached page, the carried page or the stitch buffer), while the
    /// iterator has not moved since: `None` once it has (any step, or
    /// [`Table2Iter::unlend`]), or for an entry that is not packed.
    #[inline]
    pub(crate) fn lent_value(&self) -> Option<&[u8]> {
        self.src_bytes(self.lent?).ok()
    }

    /// Slice OPT1 (speed item 1): forgets the lent entry
    /// ([`Table2Iter::lent_value`]); an owner calls it before any call
    /// that may move the iterator's buffers other than a step.
    #[inline]
    pub(crate) fn unlend(&mut self) {
        self.lent = None;
    }

    /// IL6/IL7 (design 06 §I.3.2): where ILV value `start..end` of entry
    /// `i` of the loaded group (`meta`) is lent from: the holes it touches
    /// filled first (L4; an error ends the iteration), then the view
    /// attached again and the value found where its covered pages lie (all
    /// verified when the group loaded), stitched only when they are not
    /// contiguous in one buffer ([`ilv_src`]). Out of line (IL5-IL8 review
    /// round 1, ruling 3 a and c): a runs table's per-entry path tests
    /// none of it.
    #[inline(never)]
    fn ilv_value(&mut self, meta: &FullMeta, i: usize, start: u32, end: u32) -> Result<Src> {
        if self.ilv.as_deref().is_some_and(|st| st.holes != 0)
            && !planted(Canary::IlvLendFromHole)
            && let Err(e) = self.fill_holes(meta, i)
        {
            self.meta = None;
            self.finish();
            return Err(e);
        }
        let t = lent(&self.table);
        let cached = self.cache.is_some();
        let st = self
            .ilv
            .as_deref()
            .ok_or_else(|| corrupt("an ILV group on a runs iterator"))?;
        let page = loaded_key_page(cached, &self.key, &self.span, self.cur_at, &self.ilv)?;
        let v = KeyPageView::attach_full(page, t.kernels, meta);
        let sp = IlvSpan::of(&v, start, end)?;
        if !planted(Canary::IlvLendFromHole) && (sp.j0..=sp.j1).any(|j| st.holes >> j & 1 == 1) {
            return Err(corrupt("a value on a page not filled"));
        }
        ilv_src(
            &v,
            &sp,
            cached,
            &self.runs,
            st.span_pages,
            st.carried_lp,
            st.moved,
            self.span.as_deref(),
            &st.carried,
            &mut self.value,
        )
    }

    /// The next entry, or `None` at the end.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<EntryRef<'_>>> {
        self.lent = None;
        let k = lent(&self.table).kernels;
        if lent(&self.table).is_shell() && self.shell.is_none() {
            // Slice 050: a shell's scan starts with a descent to its first
            // key page.
            self.shell_seek(&[])?;
        }
        // A loaded group with an entry left, loading the next group when
        // the loaded one is done.
        let meta = loop {
            if let Some(meta) = self.meta {
                let n = KeyPageView::attach_full(self.key_bytes()?, k, &meta).len();
                if self.pos < n {
                    break meta;
                }
                self.meta = None;
            }
            if self.next_ord >= self.end_ord() && !self.cross()? {
                if self.input && lent(&self.table).is_ilv() {
                    self.ilv_walk_end()?;
                }
                return Ok(None);
            }
            self.load(self.next_ord)?;
        };
        let i = self.pos;
        self.pos += 1;
        self.yielded = self.yielded.saturating_add(1);
        self.entry_at(meta, i)
    }
}

// ───────────────────────────── salvage (slice 059c) ─────────────────────────────

/// Slice FMT-A (repair): `UnsupportedVersion` naming `path` if a newer build
/// wrote the footer, a key page or an index page of the table file `file`.
/// Reads every page once, [`NEWER_SCAN_PAGES`] at a time, so that a repair
/// decides before it salvages or moves anything; a page is hashed only when
/// its trailer names itself, and judged only when it verifies. `listed` is
/// the identity the manifest records, if it lists the table; the one the
/// last page names itself is tried too, so a table with neither has no page
/// that verifies. What does not read is left to the salvage.
pub(crate) fn refuse_newer_table(
    file: &dyn ReadableFile,
    path: &Path,
    listed: Option<ObjectIdentity>,
    k: &Kernels,
) -> Result<()> {
    let pages = u32::try_from(file.len() / PAGE_SIZE as u64).unwrap_or(u32::MAX);
    let Some(last) = pages.checked_sub(1) else {
        return Ok(());
    };
    let mut b: PageBuf = [0u8; PAGE_SIZE];
    let own = file
        .read_exact_at(u64::from(last) * PAGE_SIZE as u64, &mut b)
        .is_ok()
        .then(|| footer_identity(&b));
    let ids = [listed, own.filter(|o| Some(*o) != listed)];
    let mut buf = vec![[0u8; PAGE_SIZE]; NEWER_SCAN_PAGES.min(pages) as usize];
    let mut first = 0u32;
    while first < pages {
        let n = NEWER_SCAN_PAGES.min(pages - first);
        let win = &mut buf[..n as usize];
        let at = u64::from(first) * PAGE_SIZE as u64;
        if file.read_exact_at(at, win.as_flattened_mut()).is_err() {
            // One bad sector must not hide the pages around it.
            for (i, p) in win.iter_mut().enumerate() {
                if file.read_exact_at(at + (i * PAGE_SIZE) as u64, p).is_err() {
                    p.fill(0);
                }
            }
        }
        for (no, p) in (first..).zip(win.iter()) {
            if le32(p, T_PAGE_NO) != no {
                continue;
            }
            for id in ids.iter().flatten() {
                newer_page_of(p, no, id, k).map_err(|e| e.in_file(|| path.to_path_buf()))?;
            }
        }
        first += n;
    }
    Ok(())
}

/// Pages [`refuse_newer_table`] reads at once.
const NEWER_SCAN_PAGES: u32 = 64;

/// Slice FMT-A: `UnsupportedVersion` if `b` verifies as page `no` of object
/// `id` and is a newer build's footer, key page or index page.
fn newer_page_of(b: &PageBuf, no: u32, id: &ObjectIdentity, k: &Kernels) -> Result<()> {
    let t = b[T_PAGE_TYPE];
    if le64(b, T_OBJECT_ID) != id.object_id {
        return Ok(());
    }
    if t == PAGE_TYPE_FOOTER {
        let u = no
            .checked_add(1)
            .and_then(|pages| unknown_footer(b, pages, id, k));
        return u.map_or(Ok(()), |u| Err(u.error()));
    }
    let paged = t == crate::page::PAGE_TYPE_DATA || t == crate::page::index::PAGE_TYPE_INDEX;
    if paged && crate::page::is_newer(b) && sealed_ok(b, id.seed(), k) {
        return Err(crate::page::newer_error(b));
    }
    Ok(())
}

/// Slice 059c (repair): the identity footer page `b` names in its own
/// bytes (store uuid, shard, object id, nonce), unverified. A manifest-lost
/// repair seals-checks the footer under it ([`parse_footer`]).
pub(crate) fn footer_identity(b: &PageBuf) -> ObjectIdentity {
    let mut store_uuid = [0u8; 16];
    store_uuid.copy_from_slice(&b[F_UUID..F_UUID + 16]);
    ObjectIdentity {
        store_uuid,
        origin_shard: le32(b, F_SHARD),
        object_id: le64(b, F_OBJECT_ID),
        nonce: le64(b, F_NONCE),
    }
}

/// Slice 059c: whether `b` is a sealed page of type `page_type`, page
/// `page_no` of the object `(object_id, seed)`: the trailer rule every
/// sealed page passes (checksum, object id, page number, type, zero codec
/// and reserved bytes).
pub(crate) fn sealed_as(
    b: &PageBuf,
    seed: u64,
    object_id: u64,
    page_no: u32,
    page_type: u8,
    k: &Kernels,
) -> bool {
    check_trailer(b, seed, object_id, page_no, page_type, "page", k).is_ok()
}

/// Slice 059c: the page type of `b` if it is a sealed page `page_no` of the
/// object `(object_id, seed)`, whatever its type.
pub(crate) fn sealed_type(
    b: &PageBuf,
    seed: u64,
    object_id: u64,
    page_no: u32,
    k: &Kernels,
) -> Option<u8> {
    let t = b[T_PAGE_TYPE];
    sealed_as(b, seed, object_id, page_no, t, k).then_some(t)
}

/// Slice 059c: one range tombstone a repair salvaged: `[start, end)`
/// (`None`: unbounded) and the newest sequence of its fragment, the only
/// one a repair needs (every version below it in the range is deleted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SalvagedFrag {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seq: Seq,
}

/// Slice 059c: the range-tombstone section `pages` (logical pages
/// `first..`) of the table with footer `f` (its `rd` set), salvaged.
/// Returns the fragments and whether the section was read whole: when
/// every page verifies and the section decodes under every rule of the
/// read path ([`decode_section`]), all of them and `true`; otherwise the
/// records of the pages before the first page that does not verify, as far
/// as they decode ([`salvage_section_prefix`]), and `false`.
pub(crate) fn salvage_section(
    f: &Footer,
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    k: &Kernels,
) -> (Vec<SalvagedFrag>, bool) {
    if let Some(rd) = &f.rd
        && let Ok(l) = decode_section(f, rd, pages, first, seed, k)
    {
        let frags = (0..l.len())
            .map(|i| SalvagedFrag {
                start: l.start(i).to_vec(),
                end: l.end(i).map(<[u8]>::to_vec),
                seq: l.seqs(i).iter().copied().max().unwrap_or(0),
            })
            .collect();
        return (frags, true);
    }
    let (frags, _) = salvage_section_prefix(pages, first, seed, f.object_id, k);
    (frags, false)
}

/// Slice 059c: the records of a range-tombstone section read up to its
/// first page that does not verify as a section page (type 9, page
/// `first + i` of `(object_id, seed)`), each page's stream bytes being its
/// first `used` bytes (at most 4,064), and decoded up to the first record
/// that does not decode whole (a record a lost page cut is dropped).
/// Returns them, and whether every page verified and the stream ended on a
/// record boundary. Every read is bounds-checked: no panic on any bytes.
pub(crate) fn salvage_section_prefix(
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    object_id: u64,
    k: &Kernels,
) -> (Vec<SalvagedFrag>, bool) {
    let mut stream = Vec::new();
    let mut whole = true;
    for (i, b) in pages.iter().enumerate() {
        let Some(no) = u32::try_from(i).ok().and_then(|i| first.checked_add(i)) else {
            whole = false;
            break;
        };
        if !sealed_as(b, seed, object_id, no, PAGE_TYPE_RANGE_DEL, k) {
            whole = false;
            break;
        }
        let used = (le32(b, RD_USED) as usize).min(RD_USED_MAX);
        stream.extend_from_slice(&b[RD_STREAM..RD_STREAM + used]);
    }
    fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let x = *b.get(*at)?;
            *at += 1;
            if i == 9 && x > 1 {
                return None;
            }
            v |= u64::from(x & 0x7F) << (7 * i);
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn record(b: &[u8], at: &mut usize) -> Option<SalvagedFrag> {
        let sl = usize::try_from(varint(b, at)?).ok()?;
        let el = usize::try_from(varint(b, at)?).ok()?;
        let n = usize::try_from(varint(b, at)?).ok()?;
        if sl > MAX_KEY_LEN || el > MAX_KEY_LEN || n == 0 {
            return None;
        }
        let start = b.get(*at..at.checked_add(sl)?)?.to_vec();
        *at += sl;
        let end = b.get(*at..at.checked_add(el)?)?.to_vec();
        *at += el;
        let bytes = n.checked_mul(8)?;
        let seqs = b.get(*at..at.checked_add(bytes)?)?;
        *at += bytes;
        let seq = seqs
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .max()
            .unwrap_or(0);
        if el > 0 && start.as_slice() >= end.as_slice() {
            return None;
        }
        Some(SalvagedFrag {
            start,
            end: (el > 0).then_some(end),
            seq,
        })
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < stream.len() {
        match record(&stream, &mut at) {
            Some(f) => out.push(f),
            None => {
                whole = false;
                break;
            }
        }
    }
    (out, whole)
}

// ───────────────────────────── verify (slice 059) ─────────────────────────────

/// Slice 059: the most pages [`verify_table`] reads at once from the group
/// and large regions and the filter (1 MiB: `verify::SCRATCH_BYTES`).
pub(crate) const VERIFY_CHUNK_PAGES: u32 = 256;

/// Slice 059: where [`verify_table`] reports.
pub(crate) trait VerifySink {
    /// One problem, `offset` bytes into the table when there is one.
    fn problem(&mut self, kind: crate::verify::ProblemKind, offset: Option<u64>, detail: String);
    /// `bytes` more read from the table.
    fn read(&mut self, bytes: u64);
    /// From now on, the table's checks hold `bytes` beside the scratch
    /// (the range-tombstone section and index pages read whole, and the
    /// structures decoded from them): the caller charges them, until the
    /// next call or the table's end.
    fn charge_meta(&mut self, bytes: u64);
    /// IL9 (design 06 §I.5.1 item 7): one problem of an ILV table, with
    /// the first rule that failed and where.
    fn ruled(
        &mut self,
        kind: crate::verify::ProblemKind,
        offset: Option<u64>,
        detail: String,
        rule: crate::verify::RuleFault,
    );
    /// Slice CC (C6): from now on, the table's codec checks hold `bytes`
    /// (its dictionaries and the stored bytes of one packed value) beside
    /// the scratch and `charge_meta`'s bytes.
    fn charge_codec(&mut self, bytes: u64);
    /// Slice CC (C6, C7): the decoder pool every packed value decodes
    /// through.
    fn pool(&self) -> &crate::compress::DecoderPool;
    /// Slice OPT1 (ruling 1): the open options' `min_value_bytes`, the
    /// floor [`EntryCounts::raw_fallback_values`] is counted against.
    fn min_value_bytes(&self) -> usize;
}

/// Slice 059: what [`verify_table`] learned from the table's own bytes.
#[derive(Debug, Default)]
pub(crate) struct TableFacts {
    /// Distinct pages read and checked.
    pub pages: u64,
    /// The footer, when it verified.
    pub footer: Option<Footer>,
    /// The range-tombstone list, when the footer has a section and it
    /// decoded.
    pub frags: Option<Arc<FragList>>,
    /// IL9 (design 06 §I.5.1 item 7), on an ILV table: value pages covered
    /// by two key pages or more, and the zero bytes after the last range's
    /// end in every value page no later range continues.
    pub shared_pages: u64,
    pub padded_bytes: u64,
    /// Slice CC (C6): the packed values (kinds 2 and 5) that decoded.
    pub packed_values: u64,
    /// Slice OPT1 (§I.6, ruling 1): the entries of the key pages that
    /// verified, by kind.
    pub entry_counts: EntryCounts,
}

/// IL9 (design 06 §I.5.1 item 3): counts one value page `Db::verify`
/// hashed on this thread ([`ilv_value_hashes`]).
#[inline]
fn count_value_hash() {
    ILV_VALUE_HASHES.with(|c| c.set(c.get() + 1));
}

/// IL9: a [`crate::verify::RuleFault`] with no key page, page or count.
fn fault(rule: crate::verify::Rule) -> crate::verify::RuleFault {
    crate::verify::RuleFault {
        rule,
        key_page: None,
        other_key_page: None,
        page: None,
        count: None,
        slot: None,
    }
}

/// IL9 (design 06 §I.2.5, P1-P5): the rule a footer that `parse_footer`
/// refused breaks, from the parser's typed tag ([`FooterFault`]): a
/// P-rule only when the footer claims to be an ILV table's (`ILV_TABLE` or
/// a non-zero `ilv_map_pages`), `None` on a runs table's footer; an
/// F-rule (slice CC, design 06 §3.3) on every table.
fn footer_rule(fp: &PageBuf, rule: crate::verify::Rule) -> Option<crate::verify::Rule> {
    use crate::verify::Rule;
    let p_rule = matches!(rule, Rule::P1 | Rule::P2 | Rule::P3 | Rule::P4 | Rule::P5);
    if p_rule && le32(fp, F_FLAGS) & FLAG_ILV_TABLE == 0 && le32(fp, F_ILV_MAP_PAGES) == 0 {
        return None;
    }
    Some(rule)
}

/// IL9 (design 06 §I.2.3, I1-I4): the rule a key page the page parser
/// refused breaks, from the parser's typed tag
/// ([`crate::page::take_page_rule`]): I1 and the F-rules on every table,
/// I2-I4 on an ILV table only; `None` for the rules every key page has
/// (D04 §1.8).
fn key_page_rule(
    tag: Option<(crate::verify::Rule, u32)>,
    ilv: bool,
) -> Option<crate::verify::Rule> {
    use crate::verify::Rule;
    let (rule, _) = tag?;
    match rule {
        Rule::I2 | Rule::I3 | Rule::I4 if !ilv => None,
        r => Some(r),
    }
}

/// Logical page `p`'s byte offset.
fn page_off(p: u32) -> Option<u64> {
    Some(u64::from(p) * PAGE_SIZE as u64)
}

/// Whether sealed page `b`'s trailer checksum verifies under `seed` (K1).
fn sealed_ok(b: &PageBuf, seed: u64, k: &Kernels) -> bool {
    b.first_chunk::<T_CHECKSUM>()
        .is_some_and(|c| k.xxh3_4088(c, seed) == le64(b, T_CHECKSUM))
}

/// The pages a verify reads: one reused buffer of at most
/// [`VERIFY_CHUNK_PAGES`] pages, and which pages were read.
struct VerifyReader<'f> {
    file: &'f dyn ReadableFile,
    buf: Option<BlockBuf>,
    /// The buffer holds logical pages `first..first + n`.
    first: u32,
    n: u32,
    /// One bit per page of the table: read at least once.
    seen: Vec<u64>,
    bytes: u64,
}

impl VerifyReader<'_> {
    /// Makes pages `start..start + need` resident, reading from `start` up
    /// to `end` (at most [`VERIFY_CHUNK_PAGES`] pages, or `need`).
    fn ensure(&mut self, start: u32, need: u32, end: u32) -> Result<()> {
        let (s, e) = (u64::from(start), u64::from(start) + u64::from(need));
        if self.buf.is_some()
            && s >= u64::from(self.first)
            && e <= u64::from(self.first) + u64::from(self.n)
        {
            return Ok(());
        }
        let n = end.saturating_sub(start).min(VERIFY_CHUNK_PAGES).max(need);
        let spare = self.buf.take();
        let b = self
            .file
            .read_block(s * PAGE_SIZE as u64, n as usize * PAGE_SIZE, spare)?;
        if b.len() != n as usize * PAGE_SIZE {
            return Err(corrupt("a short read"));
        }
        self.buf = Some(b);
        self.first = start;
        self.n = n;
        self.bytes += u64::from(n) * PAGE_SIZE as u64;
        for p in s..s + u64::from(n) {
            if let Some(w) = self.seen.get_mut((p / 64) as usize) {
                *w |= 1 << (p % 64);
            }
        }
        Ok(())
    }

    /// Resident page `p`.
    fn page(&self, p: u32) -> Option<&PageBuf> {
        let i = p.checked_sub(self.first).filter(|&i| i < self.n)? as usize;
        self.buf.as_deref()?.as_chunks::<PAGE_SIZE>().0.get(i)
    }

    /// Resident pages `p..p + n`.
    fn pages(&self, p: u32, n: usize) -> Option<&[PageBuf]> {
        let i = p.checked_sub(self.first)? as usize;
        self.buf
            .as_deref()?
            .as_chunks::<PAGE_SIZE>()
            .0
            .get(i..i.checked_add(n)?)
    }

    fn pages_seen(&self) -> u64 {
        self.seen.iter().map(|w| u64::from(w.count_ones())).sum()
    }
}

/// The large region as [`crate::page::check_large`] reads it, through the
/// verify's buffer.
struct LargeSrc<'r, 'f> {
    rd: &'r mut VerifyReader<'f>,
    /// The large region: logical pages `base..end`.
    base: u32,
    end: u32,
}

impl crate::page::LargePages for LargeSrc<'_, '_> {
    fn pages(&mut self, rel: usize, n: usize) -> Result<&[PageBuf]> {
        let p = u32::try_from(rel)
            .ok()
            .and_then(|r| self.base.checked_add(r))
            .filter(|&p| u64::from(p) + n as u64 <= u64::from(self.end))
            .ok_or_else(|| corrupt("a large extent past the large region"))?;
        let need = u32::try_from(n).map_err(|_| corrupt("a large read past 2^32 pages"))?;
        self.rd.ensure(p, need, self.end)?;
        self.rd
            .pages(p, n)
            .ok_or_else(|| corrupt("large pages not read"))
    }
}

/// The table's checks went as far as they could: the reason they stopped
/// was reported.
struct Stop;

/// Slice FMT-A: reports page `no` of a table a newer build wrote, once, and
/// ends the table's walk: its other rules are not this build's to check.
fn newer_page_stop(sink: &mut dyn VerifySink, e: Error, object_id: u64, no: u32) -> Stop {
    let e = e.in_file(|| PathBuf::from(format!("{object_id:016x}.gtb")));
    sink.problem(
        crate::verify::ProblemKind::UnsupportedVersion,
        page_off(no),
        e.to_string(),
    );
    Stop
}

/// Slice 059 (`Db::verify`): checks every byte of table `file` (`pages`
/// pages, its length checked by the caller) under the manifest's
/// `identity`, reporting each problem to `sink` and going on past it where
/// the format lets it. Reads through `scratch` (taken and given back), at
/// most [`VERIFY_CHUNK_PAGES`] pages at a time, but for the section and
/// index, read whole. Every check is the open or read path's own.
///
/// What the section and index cost is told to [`VerifySink::charge_meta`]
/// (review 1, M2): before they are read, their pages plus the decoded
/// bytes the footer implies ([`Table2::implied_bytes`] less the pages it
/// counts, as `Table2::open` charges before its second read: index level
/// 0's columns and the range-tombstone list's); once index level 0 and the
/// list are built, before any later read, the pages plus their exact bytes
/// ([`Level0::memory_bytes`], [`FragList::memory_bytes`]); and after the
/// pages are let go, those bytes alone. The checks:
///
/// - **Footer:** `parse_footer` under `identity`; a footer that verifies
///   only under the identity its own bytes name is `Mismatch`.
/// - **Filter, section, index:** each page's trailer checksum
///   (`Checksum`), then [`check_filter_page`], [`decode_section`] and
///   [`load_index`] (`Structure`).
/// - **Key pages:** each found through index level 0 when the index
///   verified (else by walking the headers): K1 (`Checksum`), then the
///   full check against level 0 ([`Table2::full_key_check`]: every page
///   rule; `Structure`), then the order across the page before (`Order`).
///   Key page 0's first key is the footer's `smallest`, and the key pages
///   hold `entries` entries.
/// - **Run pages:** [`KeyPageView::verify_run_page`] (`Checksum` when the
///   `rhash` does not match, else `Structure`).
/// - **Large region:** every extent a key page names,
///   [`crate::page::check_large`]; when every key page verified, the
///   extents tile the region.
pub(crate) fn verify_table(
    file: &Arc<dyn ReadableFile>,
    pages: u32,
    identity: &ObjectIdentity,
    k: &'static Kernels,
    scratch: &mut Option<BlockBuf>,
    sink: &mut dyn VerifySink,
) -> TableFacts {
    let mut rd = VerifyReader {
        file: &**file,
        buf: scratch.take(),
        first: 0,
        n: 0,
        seen: vec![0u64; (pages as usize).div_ceil(64)],
        bytes: 0,
    };
    let mut facts = TableFacts::default();
    let _ = verify_inner(file, pages, identity, k, &mut rd, sink, &mut facts);
    sink.read(rd.bytes);
    facts.pages = rd.pages_seen();
    *scratch = rd.buf.take();
    facts
}

#[allow(clippy::too_many_arguments)]
fn verify_inner(
    file: &Arc<dyn ReadableFile>,
    pages: u32,
    identity: &ObjectIdentity,
    k: &'static Kernels,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
    facts: &mut TableFacts,
) -> std::result::Result<(), Stop> {
    use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};

    // The footer.
    let Some(footer_no) = pages.checked_sub(1) else {
        sink.problem(P::Mismatch, None, "an empty table".into());
        return Err(Stop);
    };
    rd.ensure(footer_no, 1, pages)
        .map_err(|e| io_stop(sink, &e, page_off(footer_no)))?;
    let fp = *rd.page(footer_no).ok_or(Stop)?;
    let seed = identity.seed();
    if !sealed_ok(&fp, seed, k) {
        // Its own identity: the footer's object_id, nonce, uuid and shard.
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&fp[F_UUID..F_UUID + 16]);
        let own = ObjectIdentity {
            store_uuid: uuid,
            origin_shard: le32(&fp, F_SHARD),
            object_id: le64(&fp, F_OBJECT_ID),
            nonce: le64(&fp, F_NONCE),
        };
        if own != *identity && sealed_ok(&fp, own.seed(), k) {
            sink.problem(
                P::Mismatch,
                page_off(footer_no),
                format!(
                    "the footer is sealed for object {} nonce {:#x}, the manifest records \
                     object {} nonce {:#x} (or another store or shard)",
                    own.object_id, own.nonce, identity.object_id, identity.nonce
                ),
            );
        } else {
            sink.problem(
                P::Checksum,
                page_off(footer_no),
                format!("footer at {footer_no}: checksum mismatch"),
            );
        }
        return Err(Stop);
    }
    let f = match parse_footer_ruled(&fp, pages, identity, k) {
        Ok(f) => f,
        Err(e) if matches!(e.error, Error::UnsupportedVersion { .. }) => {
            return Err(newer_page_stop(
                sink,
                e.error,
                identity.object_id,
                footer_no,
            ));
        }
        Err(e) => {
            // Slice CC (IL9+IL10 minor 4): the rule comes from the parser's
            // typed tag, never from the text.
            let why = if vplanted(V::RewordsParserFaults) {
                "reworded".to_string()
            } else {
                e.error.to_string()
            };
            // IL9 (§I.2.5): an ILV footer's failure names its P-rule; an
            // F-rule (slice CC) is named on every table.
            match footer_rule(&fp, e.rule) {
                Some(rule) => sink.ruled(
                    P::Structure,
                    page_off(footer_no),
                    why,
                    RuleFault {
                        page: Some(footer_no),
                        ..fault(rule)
                    },
                ),
                None => sink.problem(P::Structure, page_off(footer_no), why),
            }
            return Err(Stop);
        }
    };
    facts.footer = Some(f.clone());
    // IL9 (design 06 §I.5.1): an ILV table is checked as one, by the
    // footer's `ILV_TABLE` (I1), never read as a runs table.
    let ilv = f.ilv_map_pages > 0;
    let cutoffs = match Cutoffs::new(usize::from(f.inline_max), usize::from(f.old_inline_max)) {
        Ok(c) => c,
        Err(_) => {
            sink.problem(
                P::Structure,
                page_off(footer_no),
                "footer: (C, O) out of range".into(),
            );
            return Err(Stop);
        }
    };
    let ctx = TableContext {
        object_id: f.object_id,
        seed,
        cutoffs,
        group_pages: f.group_pages,
        large_pages: f.large_pages,
        // IL9 (I1): from the footer.
        ilv,
        // Slice CB: from the footer (F1, F4).
        codec: f.codec.context(),
    };
    // Slice CC (C6): a codec table's dictionaries, each slot checked (F14)
    // before any value is decoded with it.
    let mut codec = CodecCheck::load(&f, rd, k, sink)?;

    // The filter, page by page.
    if f.entries > 0 && !vplanted(V::SkipsFilterPages) {
        let ppp = f.filter_pages_per_plane;
        let end = f.filter_first + u32::from(f.filter_planes) * ppp;
        for p in 0..u32::from(f.filter_planes) {
            for q in 0..ppp {
                let no = f.filter_first + p * ppp + q;
                rd.ensure(no, 1, end)
                    .map_err(|e| io_stop(sink, &e, page_off(no)))?;
                let b = rd.page(no).ok_or(Stop)?;
                if !sealed_ok(b, seed, k) {
                    sink.problem(
                        P::Checksum,
                        page_off(no),
                        format!("filter page at {no}: checksum mismatch"),
                    );
                } else if let Err(e) = check_filter_page(&f, b, p, q, seed, k) {
                    sink.problem(P::Structure, page_off(no), e.to_string());
                }
            }
        }
    }

    // The section and the index, read whole.
    let rd_first = rd_first(&f).map_err(|e| {
        sink.problem(P::Structure, page_off(footer_no), e.to_string());
        Stop
    })?;
    let n_meta = footer_no.saturating_sub(rd_first);
    let mut level0: Option<Level0> = None;
    // The bytes of index level 0 and the range-tombstone list, once built.
    let mut decoded = 0u64;
    // IL9: the get map (`[map_first, index_first)`, inside the read below)
    // and, when it passed M1-M6 against a verified level 0, the copy the
    // walk keeps for M7.
    let map_first = f.index_first.saturating_sub(f.ilv_map_pages);
    let mut walk = IlvWalk {
        on: ilv,
        known: true,
        ..IlvWalk::default()
    };
    if n_meta > 0 {
        let bytes = u64::from(n_meta) * PAGE_SIZE as u64;
        // What the footer implies the builds hold: `implied_bytes` counts
        // the pages from the filter's first to the footer, but the filter
        // streams through the scratch and the pages are counted here.
        let implied_pages = u64::from(footer_no.saturating_sub(f.filter_first)) * PAGE_SIZE as u64;
        let implied = Table2::implied_bytes(&f, pages).saturating_sub(implied_pages);
        sink.charge_meta(bytes.saturating_add(implied));
        let meta = file
            .read_block(u64::from(rd_first) * PAGE_SIZE as u64, bytes as usize, None)
            .map_err(|e| io_stop(sink, &Error::from(e), page_off(rd_first)))?;
        rd.bytes += bytes;
        let (mp, rest) = meta.as_chunks::<PAGE_SIZE>();
        if mp.len() != n_meta as usize || !rest.is_empty() {
            sink.problem(
                P::Mismatch,
                page_off(rd_first),
                "a short read of the index".into(),
            );
            return Err(Stop);
        }
        let skip_rd = vplanted(V::SkipsRangeDelPages);
        let skip_index = vplanted(V::SkipsIndexPages);
        let (mut rd_bad, mut index_bad) = (false, false);
        for (i, b) in mp.iter().enumerate() {
            let no = rd_first + i as u32;
            // IL9: the get map's pages are checked by M1-M7 below.
            if ilv && (map_first..f.index_first).contains(&no) {
                if let Some(w) = rd.seen.get_mut((no / 64) as usize) {
                    *w |= 1 << (no % 64);
                }
                continue;
            }
            let in_section = no < f.index_first;
            // The planted `SkipsIndexPages` checks index level 0's first
            // page only, and never the tree.
            if (in_section && skip_rd) || (!in_section && skip_index && no != f.index_first) {
                continue;
            }
            if let Some(w) = rd.seen.get_mut((no / 64) as usize) {
                *w |= 1 << (no % 64);
            }
            if !sealed_ok(b, seed, k) {
                let what = if in_section {
                    rd_bad = true;
                    "range tombstone page"
                } else {
                    index_bad = true;
                    "index page"
                };
                sink.problem(
                    P::Checksum,
                    page_off(no),
                    format!("{what} at {no}: checksum mismatch"),
                );
            }
        }
        if let Some(rdf) = &f.rd
            && !skip_rd
            && !rd_bad
        {
            let sect = mp.get(..rdf.pages as usize).unwrap_or_default();
            match decode_section(&f, rdf, sect, rd_first, seed, k) {
                Ok(l) => facts.frags = Some(Arc::new(l)),
                Err(e) => sink.problem(P::Structure, page_off(rd_first), e.to_string()),
            }
        }
        if f.entries > 0 && !skip_index && !index_bad {
            let _ = crate::page::take_page_rule();
            match load_index_at(&f, mp, rd_first, seed, k) {
                Ok(l0) => level0 = Some(l0),
                Err(e @ Error::UnsupportedVersion { .. }) => {
                    // Every index page is sealed: the first newer one is it.
                    let no = (f.index_first..footer_no)
                        .find(|no| {
                            mp.get((no - rd_first) as usize)
                                .is_some_and(crate::page::is_newer)
                        })
                        .unwrap_or(f.index_first);
                    return Err(newer_page_stop(sink, e, identity.object_id, no));
                }
                Err(e) => {
                    let why = if vplanted(V::RewordsParserFaults) {
                        "reworded".to_string()
                    } else {
                        e.to_string()
                    };
                    // Slice CC (minor 5): `FLAG_ILV` on an index page is
                    // I1, with the page (and an index page's codec F1).
                    match crate::page::take_page_rule() {
                        Some((rule @ (Rule::I1 | Rule::F1), no)) => sink.ruled(
                            P::Structure,
                            page_off(no),
                            why,
                            RuleFault {
                                page: Some(no),
                                ..fault(rule)
                            },
                        ),
                        _ => sink.problem(P::Structure, page_off(f.index_first), why),
                    }
                }
            }
        }
        // IL9 (§I.5.1 item 1): the get map, M1-M6, and M7's packing.
        if ilv {
            let at = map_first.saturating_sub(rd_first) as usize;
            if let Some(map) = mp.get(at..at + f.ilv_map_pages as usize) {
                walk.map = verify_map(&f, map, map_first, seed, k, level0.as_ref(), sink);
            }
        }
        decoded = level0.as_ref().map_or(0, Level0::memory_bytes)
            + facts.frags.as_ref().map_or(0, |l| l.memory_bytes())
            + walk.map.as_ref().map_or(0, HeldMap::memory_bytes);
        sink.charge_meta(bytes.saturating_add(decoded));
    }
    // The pages are let go; what was built from them stays.
    sink.charge_meta(decoded);
    if f.entries == 0 {
        return Ok(());
    }

    // The group region: through index level 0 when it verified.
    let empty = AlignedBuf::zeroed(0, PAGE_SIZE)
        .and_then(|b| BlockBuf::new(b, 0, 0))
        .ok();
    let full = match (level0, empty) {
        // Verify-only: no filter or index pages and no fence; only `loc`,
        // `group_last` and `full_key_check` are called on it.
        (Some(level0), Some(meta)) => Some(Table2 {
            footer: f.clone(),
            seed,
            cutoffs,
            file: Arc::clone(file),
            kernels: k,
            meta,
            level0,
            fence: Fence::Full(FenceIndex::default()),
            range_dels: None,
            ilv_get_pages: DEFAULT_ILV_GET_PAGES,
        }),
        _ => None,
    };
    let mut large: Vec<LargeRef> = Vec::new();
    let all_ok = verify_groups(
        &f,
        &ctx,
        k,
        full.as_ref(),
        rd,
        sink,
        &mut large,
        &mut walk,
        codec.as_mut(),
        &mut facts.entry_counts,
    );
    facts.shared_pages = walk.shared_pages;
    facts.padded_bytes = walk.padded_bytes;
    facts.packed_values = codec.as_ref().map_or(0, |c| c.packed_values);
    let all_ok = all_ok?;
    // Slice CC (C6): F1 and F16 exactness, on the footer page.
    if let Some(c) = &codec {
        c.finish(&f, footer_no, all_ok, sink);
    }

    // The large region: every extent a key page names.
    if f.large_pages > 0 && !vplanted(V::SkipsValuePages) {
        large.sort_by_key(|r| r.first_page);
        large.dedup();
        let end = f.large_first + f.large_pages;
        let mut next = 0u64;
        let mut tiled = true;
        for r in &large {
            if u64::from(r.first_page) != next {
                tiled = false;
            }
            next = u64::from(r.first_page) + r.extent_pages();
            let mut src = LargeSrc {
                rd: &mut *rd,
                base: f.large_first,
                end,
            };
            if let Err(fault) = crate::page::check_large(r, &ctx, &mut src, None) {
                let kind = if fault.checksum {
                    P::Checksum
                } else {
                    P::Structure
                };
                let at = fault
                    .page
                    .or(Some(u64::from(f.large_first) + u64::from(r.first_page)))
                    .map(|p| p * PAGE_SIZE as u64);
                sink.problem(kind, at, fault.error.to_string());
            }
        }
        if all_ok && (!tiled || next != u64::from(f.large_pages)) {
            sink.problem(
                P::Structure,
                page_off(f.large_first),
                "the large extents the key pages name do not tile the large region".into(),
            );
        }
    }
    Ok(())
}

/// Slice CC (C6, design 06 §3.2, §3.3, §I.5.1 item 6): what `Db::verify`
/// checks of a table whose `codec_mask` is not 0, beside the codec-0
/// checks: every directory slot's dictionary (F14, once per slot), every
/// packed value (kinds 2 and 5) decoded through the store's decoder pool
/// (F6, F7, F9), `codec_mask` exactness (F1: some key page has codec 1)
/// and `packed_raw_bytes` exactness (F16: the sum of the `raw_len`s).
///
/// A context is checked out only once a value's stored bytes are in
/// memory, held for one decode and returned before the next read. A
/// codec-0 table builds none of this (no pool checkout, one branch per
/// key page).
struct CodecCheck {
    /// The table's number: with the slot, the pool's key.
    table: u64,
    /// `dicts[s]` is slot `s`'s dictionary (slot 0: none); `None` when it
    /// failed F14 (its values are not decoded: F14 named the slot).
    dicts: Vec<Option<crate::compress::TableDict>>,
    /// The dictionaries' bytes, charged while the table is checked.
    dict_bytes: u64,
    /// One packed value's stored bytes, gathered from its pages (at most
    /// 65,535 bytes, F5).
    stored: Vec<u8>,
    /// The bytes charged for `stored`.
    stored_charged: usize,
    /// The sum of every packed value's `raw_len` (F16), while every one
    /// parsed (`sum_known`).
    raw_sum: u64,
    sum_known: bool,
    /// Key pages with codec 1 (F1's exactness).
    codec_pages: u64,
    /// Packed values that decoded.
    packed_values: u64,
}

impl CodecCheck {
    /// `None` on a codec-0 table. Reads and checks each slot's dictionary
    /// (F14), reporting a failure with its slot and page.
    fn load(
        f: &Footer,
        rd: &mut VerifyReader<'_>,
        k: &Kernels,
        sink: &mut dyn VerifySink,
    ) -> std::result::Result<Option<CodecCheck>, Stop> {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        let c = &f.codec;
        if c.codec_mask == 0 {
            return Ok(None);
        }
        let mut dicts = Vec::with_capacity(c.dicts.len() + 1);
        dicts.push(Some(crate::compress::TableDict::none()));
        let mut dict_bytes = 0u64;
        let region_end = c.dict_first.saturating_add(c.dict_pages);
        for (i, d) in c.dicts.iter().enumerate() {
            // At most 8 slots (F11).
            let slot = (i + 1) as u16;
            let len = d.len as usize;
            let n = len.div_ceil(PAGE_SIZE) as u32;
            let first = c.dict_first.saturating_add(d.first);
            rd.ensure(first, n, region_end)
                .map_err(|e| io_stop(sink, &e, page_off(first)))?;
            let Some(pages) = rd.pages(first, n as usize) else {
                return Err(Stop);
            };
            let buf = pages.as_flattened();
            let checked = if vplanted(V::CcSkipsDictCheck) {
                Ok(())
            } else {
                check_dict_bytes(buf, d, k)
            };
            let dict = checked
                .and_then(|()| {
                    crate::compress::TableDict::new(buf.get(..len).unwrap_or_default())
                        .map_err(|_| (0, "not a dictionary simdlz takes (F14)"))
                })
                .map_err(|(rel, why)| {
                    let page = first.saturating_add(rel);
                    sink.ruled(
                        P::Checksum,
                        page_off(page),
                        format!("dictionary slot {slot} at page {page}: {why}"),
                        RuleFault {
                            page: Some(page),
                            slot: Some(slot),
                            ..fault(Rule::F14)
                        },
                    );
                });
            if dict.is_ok() {
                dict_bytes += d.len as u64;
            }
            dicts.push(dict.ok());
        }
        sink.charge_codec(dict_bytes);
        Ok(Some(CodecCheck {
            table: f.object_id,
            dicts,
            dict_bytes,
            stored: Vec::new(),
            stored_charged: 0,
            raw_sum: 0,
            sum_known: true,
            codec_pages: 0,
            packed_values: 0,
        }))
    }

    /// Key page `v` at `at` (bytes `page`), verified, with codec 1: each
    /// packed value's stored bytes gathered from the key page, its run
    /// pages or its covered pages (ILV), its `raw_len` summed and the value
    /// decoded. A failure is reported with its rule, key page and slot,
    /// unless a page it touched failed its hash (that was reported).
    #[allow(clippy::too_many_arguments)]
    fn key_page(
        &mut self,
        v: &KeyPageView<'_>,
        at: u32,
        page: &PageBuf,
        gp: u32,
        k: &Kernels,
        rd: &mut VerifyReader<'_>,
        sink: &mut dyn VerifySink,
        seen: PageMemo,
    ) -> std::result::Result<(), Stop> {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        self.codec_pages += 1;
        let slot = v.dict();
        let skip_decode = vplanted(V::CcSkipsPackedDecode);
        // Slice CD (CC review minor 2): the hash check of each value page
        // of this key page, once; slice OPT1 (speed item 6): starting from
        // the checks the run-page and covered-page walks made (`seen`).
        let mut memo = seen;
        for i in 0..v.len() {
            if !matches!(v.kind_at(i), ValueKind::PackedValue | ValueKind::PackedRun) {
                continue;
            }
            let Some(ok) = self.gather(v, i, at, page, gp, rd, sink)? else {
                // Not gathered (a page past the group): the sum is unknown.
                self.sum_known = false;
                continue;
            };
            // CC review minor 2: a value over a page that failed its hash
            // (reported as that, by the run-page or covered-page check) is
            // neither summed nor decoded: the sum is unknown, not wrong.
            if !ok && !Self::pages_ok(v, i, at, k, rd, &mut memo) {
                self.sum_known = false;
                continue;
            }
            let failed = match crate::compress::parse_raw_len(&self.stored) {
                Ok((raw, _)) => {
                    self.raw_sum = self.raw_sum.saturating_add(raw as u64);
                    if skip_decode {
                        continue;
                    }
                    // A slot whose dictionary failed F14 is not decoded.
                    let Some(Some(dict)) = self.dicts.get(usize::from(slot)) else {
                        continue;
                    };
                    let r = {
                        let mut d = sink.pool().checkout(self.table, slot, dict);
                        d.unpack_ruled(&self.stored).map(|_| ())
                    };
                    match r {
                        Ok(()) => {
                            self.packed_values += 1;
                            continue;
                        }
                        Err(f) => f,
                    }
                }
                Err(_) => {
                    self.sum_known = false;
                    crate::compress::DecodeFault::F6
                }
            };
            let (rule, why) = match failed {
                crate::compress::DecodeFault::F6 => (
                    Rule::F6,
                    "raw_len is not canonical, in 2..=65,536 and above the stored length (F6)",
                ),
                crate::compress::DecodeFault::F9 => (
                    Rule::F9,
                    "the block is not exactly the stored bytes after the varint (F9)",
                ),
                crate::compress::DecodeFault::F7 => (
                    Rule::F7,
                    "the block does not decode to exactly raw_len bytes (F7)",
                ),
            };
            sink.ruled(
                P::Structure,
                page_off(at),
                format!("key page at {at}: entry {i}, a packed value of slot {slot}: {why}"),
                RuleFault {
                    key_page: Some(at),
                    page: Some(at),
                    slot: Some(slot),
                    ..fault(rule)
                },
            );
        }
        Ok(())
    }

    /// Gathers entry `i`'s stored bytes into `stored`. `Some(true)` when
    /// gathered from the key page alone (its checksum verified), `Some(false)`
    /// from other pages too (whose hashes `pages_ok` checks on a failure),
    /// `None` when a page is not in the group.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &mut self,
        v: &KeyPageView<'_>,
        i: usize,
        at: u32,
        page: &PageBuf,
        gp: u32,
        rd: &mut VerifyReader<'_>,
        sink: &mut dyn VerifySink,
    ) -> std::result::Result<Option<bool>, Stop> {
        self.stored.clear();
        let from_key_page = match v.value(i) {
            ValueLoc::Inline { start, end } => {
                let Some(b) = page.get(start..end) else {
                    return Ok(None);
                };
                self.stored.extend_from_slice(b);
                true
            }
            ValueLoc::Run { start, end } => {
                let head = v.ilv().map_or(0, |r| usize::from(r.head));
                let (s, e) = (head + start as usize, head + end as usize);
                if e <= s {
                    return Ok(None);
                }
                // One value (F5: at most 65,535 bytes), never a doubling.
                self.stored.reserve_exact(e - s);
                for j in s / PAGE_SIZE..=(e - 1) / PAGE_SIZE {
                    let j32 = j as u32;
                    let no = match v.ilv() {
                        Some(_) => match v.covered_page(j32) {
                            Some(no) => no,
                            None => return Ok(None),
                        },
                        None => at + 1 + j32,
                    };
                    if no >= gp {
                        return Ok(None);
                    }
                    if rd.page(no).is_none() {
                        rd.ensure(no, 1, gp)
                            .map_err(|e| io_stop(sink, &e, page_off(no)))?;
                    }
                    let Some(b) = rd.page(no) else {
                        return Ok(None);
                    };
                    let lo = s.max(j * PAGE_SIZE) - j * PAGE_SIZE;
                    let hi = e.min((j + 1) * PAGE_SIZE) - j * PAGE_SIZE;
                    self.stored.extend_from_slice(&b[lo..hi]);
                }
                false
            }
            ValueLoc::None | ValueLoc::Large(_) => return Ok(None),
        };
        if self.stored.capacity() > self.stored_charged {
            self.stored_charged = self.stored.capacity();
            sink.charge_codec(self.dict_bytes.saturating_add(self.stored_charged as u64));
        }
        Ok(Some(from_key_page))
    }

    /// Whether every page entry `i`'s stored bytes lie in has the hash its
    /// key page gives it (a run page's or a covered page's `rhash`): a
    /// value over a page that failed its hash was reported as that. Each
    /// page (by its index `j` in the key page's run or range) is hashed
    /// once per key page (`memo`).
    fn pages_ok(
        v: &KeyPageView<'_>,
        i: usize,
        at: u32,
        k: &Kernels,
        rd: &VerifyReader<'_>,
        memo: &mut PageMemo,
    ) -> bool {
        let ValueLoc::Run { start, end } = v.value(i) else {
            return true;
        };
        let head = v.ilv().map_or(0, |r| usize::from(r.head));
        let (s, e) = (head + start as usize, head + end as usize);
        if e <= s {
            return true;
        }
        (s / PAGE_SIZE..=(e - 1) / PAGE_SIZE).all(|j| {
            let j = j as u32;
            if let Some(ok) = memo.get(j) {
                return ok;
            }
            let ok = match v.ilv() {
                Some(_) => {
                    let (Some(no), Some(h)) = (v.covered_page(j), v.covered_hash(j)) else {
                        return false;
                    };
                    // OPT1 red commit (speed item 6): a value page this
                    // check hashes is counted as every other hash of
                    // `Db::verify` is ([`ilv_value_hashes`]).
                    rd.page(no).is_some_and(|b| {
                        count_value_hash();
                        k.xxh3_4096(b, crate::coding::SEED_FILE) == h
                    })
                }
                None => rd
                    .page(at + 1 + j)
                    .is_some_and(|b| v.run_page_hash_ok(j, b)),
            };
            memo.set(j, ok);
            ok
        })
    }

    /// After the walk: F1 (`codec_mask` set, no key page has codec 1) and
    /// F16 (`packed_raw_bytes` is not the sum of the `raw_len`s), on the
    /// footer page, when every key page verified (`all_ok`) and every
    /// value header parsed.
    fn finish(&self, f: &Footer, footer_no: u32, all_ok: bool, sink: &mut dyn VerifySink) {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        if !all_ok {
            return;
        }
        if self.codec_pages == 0 && !vplanted(V::CcSkipsCodecMaskExact) {
            sink.ruled(
                P::Structure,
                page_off(footer_no),
                format!(
                    "footer: codec_mask {:#04x} names simdlz, but no key page has codec 1 (F1)",
                    f.codec.codec_mask
                ),
                RuleFault {
                    page: Some(footer_no),
                    ..fault(Rule::F1)
                },
            );
        }
        if self.sum_known
            && self.raw_sum != f.codec.packed_raw_bytes
            && !vplanted(V::CcSkipsPackedRawExact)
        {
            sink.ruled(
                P::Structure,
                page_off(footer_no),
                format!(
                    "footer: packed_raw_bytes {} is not the {} bytes the value headers sum to (F16)",
                    f.codec.packed_raw_bytes, self.raw_sum
                ),
                RuleFault {
                    page: Some(footer_no),
                    ..fault(Rule::F16)
                },
            );
        }
    }
}

/// Slice CD (CC review minor 2): one key page's value-page hash checks,
/// by the page's index in the key page's run or range (the first 64).
#[derive(Debug, Default, Clone, Copy)]
struct PageMemo {
    known: u64,
    ok: u64,
}

impl PageMemo {
    fn get(&self, j: u32) -> Option<bool> {
        (j < 64 && self.known >> j & 1 == 1).then_some(self.ok >> j & 1 == 1)
    }

    fn set(&mut self, j: u32, ok: bool) {
        if j < 64 {
            self.known |= 1 << j;
            self.ok |= u64::from(ok) << j;
        }
    }
}

/// IL9 (design 06 §I.5.1 items 1 and 5): a verified get map, kept for
/// the walk's M7: its pages (`ilv_map_pages`, charged with the table's
/// metadata) and each key page's record offset.
#[derive(Debug, Default)]
struct HeldMap {
    pages: Vec<PageBuf>,
    offsets: Vec<u32>,
    first: u32,
}

impl HeldMap {
    fn memory_bytes(&self) -> u64 {
        (self.pages.capacity() * PAGE_SIZE + self.offsets.capacity() * size_of::<u32>()) as u64
    }

    /// Key page ordinal `o`'s record bytes and its map page (logical).
    fn record(&self, o: u32) -> Option<(&[u8], u32)> {
        let off = *self.offsets.get(o as usize)? as usize;
        let i = off / PAGE_SIZE;
        let b = self.pages.get(i)?.get(off % PAGE_SIZE..PAYLOAD_END)?;
        let len = ilv_record_len(b)?;
        Some((&b[..len], self.first.checked_add(i as u32)?))
    }
}

/// IL9 (design 06 §I.5.1 item 1): the get map `map` (logical pages
/// `first..`) of footer `f`: M1-M4, then each record's M5 and M6 against
/// index level 0 (when it verified), then M7's packing (greedy). Reports
/// each failure with its rule; returns the map for M7's record check when
/// every rule held and level 0 verified.
fn verify_map(
    f: &Footer,
    map: &[PageBuf],
    first: u32,
    seed: u64,
    k: &Kernels,
    l0: Option<&Level0>,
    sink: &mut dyn VerifySink,
) -> Option<HeldMap> {
    use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
    let report = |sink: &mut dyn VerifySink, m: MapFault| {
        let key_page = m
            .ordinal
            .and_then(|o| l0.and_then(|l| l.pages.get(o).copied()));
        let kind = if m.checksum {
            P::Checksum
        } else {
            P::Structure
        };
        sink.ruled(
            kind,
            page_off(m.page),
            m.why,
            RuleFault {
                key_page,
                page: Some(m.page),
                ..fault(m.rule)
            },
        );
    };
    let offsets = match ilv_map_offsets(map, first, seed, f.object_id, f.key_pages, k) {
        Ok(o) => o,
        Err(m) => {
            report(sink, m);
            return None;
        }
    };
    let l0 = l0?;
    if l0.runs.len() != offsets.len() || l0.pages.len() != offsets.len() {
        return None;
    }
    let mut ok = true;
    for i in 0..offsets.len() {
        if let Err((rule, why)) = check_ilv_record(map, &offsets, i, l0) {
            ok = false;
            report(
                sink,
                MapFault {
                    rule,
                    page: first.saturating_add(offsets[i] / PAGE_SIZE as u32),
                    ordinal: Some(i),
                    checksum: false,
                    why,
                },
            );
        }
    }
    if !ok {
        return None;
    }
    // M7, the packing: the first record of each page after the first did
    // not fit in the page before it.
    if !vplanted(V::IlvSkipsMapCanonical) {
        let mut prev_page = 0usize;
        for (i, &off) in offsets.iter().enumerate() {
            let pi = off as usize / PAGE_SIZE;
            if pi == prev_page {
                continue;
            }
            prev_page = pi;
            let (Some(before), Some(here)) = (map.get(pi - 1), map.get(pi)) else {
                continue;
            };
            let used = le32(before, ILV_MAP_USED) as usize;
            let len = ilv_record_len(&here[off as usize % PAGE_SIZE..PAYLOAD_END]).unwrap_or(0);
            if used + len <= ILV_MAP_USED_MAX {
                report(
                    sink,
                    MapFault {
                        rule: Rule::M7,
                        page: first.saturating_add(pi as u32),
                        ordinal: Some(i),
                        checksum: false,
                        why: format!(
                            "get map: key page {i}'s record starts map page {} although it fits \
                             the page before (the packing is not greedy)",
                            first.saturating_add(pi as u32)
                        ),
                    },
                );
                return None;
            }
        }
    }
    Some(HeldMap {
        pages: map.to_vec(),
        offsets,
        first,
    })
}

/// IL9: how a value page the walk is done with ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PadEnd {
    /// A later range continues it to its end: no pad.
    None,
    /// No later range continues it: zero after the last range's end (I7).
    Checked,
    /// As `Checked`, but a key page between did not verify, so whether a
    /// range continued it is not known: counted, not checked.
    Unknown,
}

/// IL9 (design 06 §I.5.1 items 3 and 4): the value page the walk holds,
/// hashed once, and what its covering `rhash` entries said.
#[derive(Debug, Clone, Copy)]
struct Shared {
    page: u32,
    hash: u64,
    /// Where the last range ending in it ends (`1..=4,096`), and that
    /// range's key page.
    end: usize,
    end_kp: u32,
    /// Whether the page's bytes from `end` are zero, and (when not) one
    /// past its last non-zero byte.
    zero_from_end: bool,
    nz_end: usize,
    /// Covering entries compared; the first's key page and entry.
    cover: u32,
    first_kp: u32,
    first_entry: u64,
    /// Entries that differ from the page's hash, and the first one's key
    /// page.
    diff: u32,
    first_diff_kp: u32,
    /// The first two covering key pages whose entries differ (I8).
    pair: Option<(u32, u32)>,
}

impl Shared {
    fn new(page: u32, hash: u64, bytes: &PageBuf, end: usize, end_kp: u32, k: &Kernels) -> Shared {
        let mut s = Shared {
            page,
            hash,
            end,
            end_kp,
            zero_from_end: true,
            nz_end: 0,
            cover: 0,
            first_kp: 0,
            first_entry: 0,
            diff: 0,
            first_diff_kp: 0,
            pair: None,
        };
        s.pad_of(bytes, k);
        s
    }

    /// Records where the page's bytes stop being zero, from `end` on: the
    /// kernel's zero test first, the last non-zero byte only when it
    /// fails (a shared page, whose later ranges follow `end`).
    fn pad_of(&mut self, bytes: &PageBuf, k: &Kernels) {
        let tail = bytes.get(self.end.min(PAGE_SIZE)..).unwrap_or_default();
        self.zero_from_end = zero(k, tail);
        self.nz_end = if self.zero_from_end {
            self.end
        } else {
            bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)
        };
    }

    /// One covering key page's entry for the page.
    fn compare(&mut self, kp: u32, entry: u64) {
        use crate::verify::{Canary as V, planted as vplanted};
        if self.cover > 0 && vplanted(V::IlvComparesFirstSharer) {
            return;
        }
        if self.cover == 0 {
            self.first_kp = kp;
            self.first_entry = entry;
        }
        self.cover += 1;
        if entry != self.hash {
            if self.diff == 0 {
                self.first_diff_kp = kp;
            }
            self.diff += 1;
        }
        if self.pair.is_none() && entry != self.first_entry {
            self.pair = Some((self.first_kp, kp));
        }
    }
}

/// IL9 (design 06 §I.5.1 items 3-5): `Db::verify`'s walk of an ILV
/// table's stream, one key page at a time in order. Every value page is
/// hashed once, as the key page that writes its first byte passes (or,
/// when that key page did not verify, as the first later one that covers
/// it does), and compared with every covering `rhash` entry (I5, I8); the
/// walk checks that each continued range starts where the one before
/// ended (I6) and that a page no later range continues is zero past its
/// last range (I7); each key page's map record is recomputed (M7).
#[derive(Debug, Default)]
struct IlvWalk {
    /// The table is an ILV table.
    on: bool,
    /// The map, when it verified (M7).
    map: Option<HeldMap>,
    /// The last value page a range ended in (the stream's partial page),
    /// while a later range may still continue it.
    cur: Option<Shared>,
    /// Whether the walk knows where the range before ended (false after a
    /// key page that did not verify).
    known: bool,
    shared_pages: u64,
    padded_bytes: u64,
    /// Scratch: an entry, and the recomputed record.
    entry: Option<PageEntry>,
    rec: Vec<u8>,
}

impl IlvWalk {
    /// Hashes value page `no` (read through `rd`), counting it.
    fn hash_page(
        rd: &mut VerifyReader<'_>,
        no: u32,
        gp: u32,
        k: &Kernels,
        sink: &mut dyn VerifySink,
    ) -> std::result::Result<(u64, PageBuf), Stop> {
        rd.ensure(no, 1, gp)
            .map_err(|e| io_stop(sink, &e, page_off(no)))?;
        let b = *rd.page(no).ok_or(Stop)?;
        count_value_hash();
        Ok((k.xxh3_4096(&b, crate::coding::SEED_FILE), b))
    }

    /// Key page `at` (verified as `v`): its covered pages and the stream.
    /// Slice OPT1 (speed item 6): each covered page's hash check against
    /// this key page's `rhash` entry is noted in `seen` (by its index in
    /// the range), so the packed-value check reuses it.
    #[allow(clippy::too_many_arguments)]
    fn key_page(
        &mut self,
        v: &KeyPageView<'_>,
        at: u32,
        gp: u32,
        k: &Kernels,
        rd: &mut VerifyReader<'_>,
        sink: &mut dyn VerifySink,
        seen: &mut PageMemo,
    ) -> std::result::Result<(), Stop> {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        let Some(r) = v.ilv() else {
            return Ok(());
        };
        let skip_walk = vplanted(V::IlvSkipsStreamWalk);
        let head = usize::from(r.head);
        let covered = r.covered.clamp(1, MAX_RUN_PAGES as u32);
        let last_j = covered - 1;
        let end = (head + v.run_len() as usize).saturating_sub(last_j as usize * PAGE_SIZE);
        let unknown = if self.known {
            PadEnd::Checked
        } else {
            PadEnd::Unknown
        };
        if head > 0 {
            let same = self.cur.as_ref().is_some_and(|c| c.page == r.base);
            if self.known
                && !skip_walk
                && !(same && self.cur.as_ref().is_some_and(|c| c.end == head))
            {
                sink.ruled(
                    P::Structure,
                    page_off(at),
                    format!(
                        "key page at {at}: its range starts at page {} offset {head}, not where \
                         the stream's range before it ended (I6)",
                        r.base
                    ),
                    RuleFault {
                        key_page: Some(at),
                        page: Some(at),
                        ..fault(Rule::I6)
                    },
                );
            }
            if !same {
                self.end_page(unknown, k, sink);
                // The carried page is not the one in hand (the key page
                // that wrote it did not verify, or I6 failed): hash it now.
                let (h, b) = Self::hash_page(rd, r.base, gp, k, sink)?;
                self.cur = Some(Shared::new(r.base, h, &b, head, at, k));
            } else if vplanted(V::IlvHashesPerSharer) {
                let _ = Self::hash_page(rd, r.base, gp, k, sink)?;
            }
            let entry = v.covered_hash(0).unwrap_or(0);
            if let Some(c) = self.cur.as_mut() {
                if c.page == r.base
                    && let Some(want) = v.covered_hash(0)
                {
                    seen.set(0, c.hash == want);
                }
                c.compare(at, entry);
                if covered == 1 {
                    // The range lies in the carried page.
                    c.end = end;
                    c.end_kp = at;
                    if !c.zero_from_end && c.nz_end <= end {
                        c.zero_from_end = true;
                    }
                }
            }
            if covered == 1 {
                self.known = true;
                return Ok(());
            }
            // The range runs through the carried page's end.
            self.end_page(PadEnd::None, k, sink);
        } else {
            self.end_page(unknown, k, sink);
        }
        // Its own pages: each hashed once, here.
        rd.ensure(at, 1 + v.run_pages(), gp)
            .map_err(|e| io_stop(sink, &e, page_off(at)))?;
        let first_own = u32::from(head > 0);
        for j in first_own..covered {
            let Some(no) = v.covered_page(j) else { break };
            let Some(b) = rd.page(no) else {
                sink.problem(
                    P::Structure,
                    page_off(no),
                    format!("key page at {at}: value page {no} not read"),
                );
                break;
            };
            let b = *b;
            count_value_hash();
            let h = k.xxh3_4096(&b, crate::coding::SEED_FILE);
            if let Some(want) = v.covered_hash(j) {
                seen.set(j, h == want);
            }
            let page_end = if j == last_j { end } else { PAGE_SIZE };
            let mut c = Shared::new(no, h, &b, page_end, at, k);
            c.compare(at, v.covered_hash(j).unwrap_or(0));
            self.cur = Some(c);
            if j != last_j {
                self.end_page(PadEnd::None, k, sink);
            }
        }
        self.known = true;
        Ok(())
    }

    /// The walk is done with the page it holds: its I5 and I8 findings
    /// (§I.5.1's report order), its count, and its pad (I7).
    fn end_page(&mut self, pad: PadEnd, _k: &Kernels, sink: &mut dyn VerifySink) {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        let Some(c) = self.cur.take() else {
            return;
        };
        if c.cover >= 2 {
            self.shared_pages += 1;
        }
        if c.diff > 0 {
            let (kp, count) = match c.pair {
                None => (c.first_kp, c.cover),
                Some(_) => (c.first_diff_kp, c.diff),
            };
            sink.ruled(
                P::Checksum,
                page_off(c.page),
                format!(
                    "value page {}: its hash is not the rhash entry of {count} of the {} key \
                     pages that cover it (I5)",
                    c.page, c.cover
                ),
                RuleFault {
                    key_page: Some(kp),
                    page: Some(c.page),
                    count: Some(count),
                    ..fault(Rule::I5)
                },
            );
            if let Some((a, b)) = c.pair {
                sink.ruled(
                    P::Checksum,
                    page_off(c.page),
                    format!(
                        "value page {}: key pages at {a} and {b} hold different rhash entries \
                         for it (I8)",
                        c.page
                    ),
                    RuleFault {
                        key_page: Some(a),
                        other_key_page: Some(b),
                        page: Some(c.page),
                        ..fault(Rule::I8)
                    },
                );
            }
        }
        if pad != PadEnd::None {
            self.padded_bytes += PAGE_SIZE.saturating_sub(c.end) as u64;
            let dirty = !c.zero_from_end && c.nz_end > c.end;
            if pad == PadEnd::Checked && c.diff == 0 && dirty && !vplanted(V::IlvSkipsStreamWalk) {
                sink.ruled(
                    P::Structure,
                    page_off(c.page),
                    format!(
                        "value page {}: a non-zero byte after the stream's end at {} (I7)",
                        c.page, c.end
                    ),
                    RuleFault {
                        key_page: Some(c.end_kp),
                        page: Some(c.page),
                        ..fault(Rule::I7)
                    },
                );
            }
        }
    }

    /// The table's end: its last value page ends padded.
    fn end_table(&mut self, k: &Kernels, sink: &mut dyn VerifySink) {
        let pad = if self.known {
            PadEnd::Checked
        } else {
            PadEnd::Unknown
        };
        self.end_page(pad, k, sink);
    }

    /// M7 (§I.5.1 item 5): key page ordinal `o` at `at` (verified as `v`):
    /// its map record, recomputed as the builder writes it, equals the
    /// stored one.
    fn record(&mut self, v: &KeyPageView<'_>, o: u32, at: u32, sink: &mut dyn VerifySink) {
        use crate::verify::{Canary as V, ProblemKind as P, Rule, RuleFault, planted as vplanted};
        if vplanted(V::IlvSkipsMapCanonical) {
            return;
        }
        let Some(map) = self.map.as_ref() else {
            return;
        };
        let Some((stored, map_page)) = map.record(o) else {
            return;
        };
        let entry = self.entry.get_or_insert_with(scratch_entry);
        ilv_record_of(v, at, entry, &mut self.rec);
        if stored != self.rec.as_slice() {
            sink.ruled(
                P::Structure,
                page_off(map_page),
                format!(
                    "get map: key page at {at}'s record is not the one its key page gives (M7)"
                ),
                RuleFault {
                    key_page: Some(at),
                    page: Some(map_page),
                    ..fault(Rule::M7)
                },
            );
        }
    }
}

/// IL9 (§I.2.4, M7): key page `v` at logical page `at`'s get-map record,
/// as the builder writes it (`page::builder`'s `ilv_record`), into `out`.
fn ilv_record_of(v: &KeyPageView<'_>, at: u32, entry: &mut PageEntry, out: &mut Vec<u8>) {
    out.clear();
    let Some(r) = v.ilv() else {
        out.push(ILV_REC_NONE);
        return;
    };
    let head = usize::from(r.head);
    let mut pairs = [(0u8, 0u8); MAX_ENTRIES];
    let mut count = 0usize;
    let mut slot_of = [0u16; 256];
    for i in 0..v.len() {
        // Slice CB (§I.8): a kind 5 value is out of line in the stream too.
        if !matches!(v.kind_at(i), ValueKind::Run | ValueKind::PackedRun) {
            continue;
        }
        let ValueLoc::Run { start, end } = v.value(i) else {
            continue;
        };
        let (s, e) = (head + start as usize, head + end as usize);
        let (j0, j1) = (s / PAGE_SIZE, e.saturating_sub(1) / PAGE_SIZE);
        let last = (if head > 0 { j1 } else { j1 + 1 }).min(0x7F) as u8;
        let carried = if head > 0 && j0 == 0 { 0x80 } else { 0 };
        v.entry_into(i, entry);
        let t = tag(key_hash(&entry.key));
        match slot_of[usize::from(t)] {
            0 => {
                if let Some(p) = pairs.get_mut(count) {
                    *p = (t, carried | last);
                }
                count += 1;
                slot_of[usize::from(t)] = count as u16;
            }
            n => {
                if let Some((_, x)) = pairs.get_mut(usize::from(n) - 1) {
                    *x = (*x & 0x80) | carried | (*x & 0x7F).max(last);
                }
            }
        }
    }
    if count > 254 {
        out.push(ILV_REC_UNLISTED);
        return;
    }
    let d = if head > 0 {
        at.saturating_sub(r.base).min(255) as u8
    } else {
        0
    };
    out.push(count as u8);
    out.push(d);
    for &(t, x) in &pairs[..count] {
        out.push(t);
        out.push(x);
    }
}

/// Reports an I/O error reading the table (`Missing` for `NotFound`,
/// `Mismatch` for a short file, else `Structure`) and stops its checks.
fn io_stop(sink: &mut dyn VerifySink, e: &Error, at: Option<u64>) -> Stop {
    use crate::verify::ProblemKind as P;
    let kind = match e {
        Error::Io(io) if io.kind() == std::io::ErrorKind::UnexpectedEof => P::Mismatch,
        Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound => P::Missing,
        _ => P::Structure,
    };
    sink.problem(kind, at, format!("reading the table: {e}"));
    Stop
}

/// [`verify_table`]'s walk of the group region: each key page through
/// index level 0 (`full`, when the index verified), else by walking the
/// headers from page 0 (after a page that fails, on to the next page that
/// is a valid key page, silently). Collects the large references of the
/// key pages that verified into `large`. Returns whether every key page
/// verified.
#[allow(clippy::too_many_arguments)]
fn verify_groups(
    f: &Footer,
    ctx: &TableContext,
    k: &'static Kernels,
    full: Option<&Table2>,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
    large: &mut Vec<LargeRef>,
    walk: &mut IlvWalk,
    mut codec: Option<&mut CodecCheck>,
    counts: &mut EntryCounts,
) -> std::result::Result<bool, Stop> {
    use crate::verify::{Canary as V, ProblemKind as P, planted as vplanted};
    let gp = f.group_pages;
    let packs = f.codec.codec_mask != 0;
    let min_value_bytes = sink.min_value_bytes();
    let skip_runs = vplanted(V::SkipsRunPages);
    let mut all_ok = true;
    let mut entries = 0u64;
    let mut key_pages = 0u64;
    // The key page before, when it verified: its CONT_NEXT, and (walking
    // the headers) its last entry.
    let mut prev_next: Option<bool> = None;
    let mut last = scratch_entry();
    let mut have_last = false;
    let (mut o, mut p) = (0u32, 0u32);
    let mut resync = false;
    loop {
        let (g, span) = match full {
            Some(t) => {
                if o >= f.key_pages {
                    break;
                }
                let g = t.loc(o).map_err(|e| {
                    sink.problem(P::Structure, None, e.to_string());
                    Stop
                })?;
                (Some(g), 1 + u32::from(g.run))
            }
            None => {
                if p >= gp {
                    break;
                }
                (None, (gp - p).min(1 + MAX_RUN_PAGES as u32))
            }
        };
        let at = g.map_or(p, |g| g.page);
        rd.ensure(at, span, gp)
            .map_err(|e| io_stop(sink, &e, page_off(at)))?;
        // A copy: an ILV key page's carried page may be read apart (IL9).
        let kbuf: PageBuf = *rd.page(at).ok_or(Stop)?;
        let page = &kbuf;
        let sum = page
            .first_chunk::<{ gluon_simd::page::CHECKSUM_LEN }>()
            .map(|c| k.xxh3_4088(c, ctx.seed));
        let checked = if sum != Some(le64(page, T_CHECKSUM)) {
            if !resync {
                sink.problem(
                    P::Checksum,
                    page_off(at),
                    format!("key page at {at}: checksum mismatch"),
                );
            }
            None
        } else {
            let _ = crate::page::take_page_rule();
            let r = match (full, &g) {
                (Some(t), Some(g)) => t.full_key_check(page, g, sum, None),
                _ => KeyPageView::parse_summed(page, at, ctx, k, sum),
            };
            match r {
                Ok(v) => Some(v),
                Err(e @ Error::UnsupportedVersion { .. }) => {
                    return Err(newer_page_stop(sink, e, ctx.object_id, at));
                }
                Err(e) => {
                    let tag = crate::page::take_page_rule();
                    if !resync {
                        let why = if vplanted(V::RewordsParserFaults) {
                            "reworded".to_string()
                        } else {
                            e.to_string()
                        };
                        // IL9 (§I.2.3): an ILV key page names its I-rule;
                        // slice CC: I1 and the F-rules on every table, from
                        // the parser's typed tag.
                        match key_page_rule(tag, ctx.ilv) {
                            Some(rule) => sink.ruled(
                                P::Structure,
                                page_off(at),
                                why,
                                crate::verify::RuleFault {
                                    key_page: Some(at),
                                    page: Some(at),
                                    ..fault(rule)
                                },
                            ),
                            None => sink.problem(P::Structure, page_off(at), why),
                        }
                    }
                    None
                }
            }
        };
        let Some(v) = checked else {
            all_ok = false;
            prev_next = None;
            have_last = false;
            // IL9: where this key page's range ended is not known.
            walk.known = false;
            match full {
                Some(_) => o += 1,
                None => {
                    resync = true;
                    p = at + 1;
                }
            }
            continue;
        };
        resync = false;
        key_pages += 1;
        entries += v.len() as u64;
        // Slice OPT1 (ruling 1): its entries by kind, from this walk.
        counts.add_page(&v, packs, min_value_bytes);

        // Across the key page before.
        if at == 0 {
            if v.cont_prev() {
                sink.problem(
                    P::Structure,
                    page_off(at),
                    format!("key page at {at}: CONT_PREV on key page 0"),
                );
            }
            if v.cmp_key(0, &f.smallest) != Ordering::Equal {
                sink.problem(
                    P::Structure,
                    page_off(at),
                    "key page 0's first key is not the footer's smallest".into(),
                );
            }
        } else {
            if prev_next.is_some_and(|n| n != v.cont_prev()) {
                sink.problem(
                    P::Structure,
                    page_off(at),
                    format!("key page at {at}: CONT_PREV disagrees with the previous CONT_NEXT"),
                );
            }
            let before = match full {
                Some(t) => o.checked_sub(1).and_then(|q| t.group_last(q)),
                None => have_last.then_some((last.key.as_slice(), last.seq)),
            };
            if let Some((pk, ps)) = before
                && !order_across(v.cmp_key(0, pk), ps, v.seq_at(0), v.cont_prev())
            {
                sink.problem(
                    P::Order,
                    page_off(at),
                    format!("key page at {at}: out of internal order with the previous key page"),
                );
            }
        }
        let next = at + 1 + v.run_pages();
        if full.is_none() && next >= gp && v.cont_next() {
            sink.problem(
                P::Structure,
                page_off(at),
                format!("key page at {at}: CONT_NEXT on the last key page"),
            );
        }

        // IL9 (§I.5.1 items 3-5): an ILV key page's covered pages, the
        // stream walk and its map record.
        // Slice OPT1 (speed item 6): the value-page hash checks made here,
        // reused by the packed-value check below.
        let mut seen = PageMemo::default();
        if walk.on {
            if !skip_runs {
                walk.key_page(&v, at, gp, k, rd, sink, &mut seen)?;
            }
            if full.is_some() {
                walk.record(&v, o, at, sink);
            }
        }
        // Its run pages.
        if !skip_runs && !walk.on {
            for j in 0..v.run_pages() {
                let no = at + 1 + j;
                let Some(rp) = rd.page(no) else {
                    sink.problem(
                        P::Structure,
                        page_off(no),
                        format!("group at {at}: run page {j} not read"),
                    );
                    break;
                };
                match v.verify_run_page(j, rp) {
                    Ok(()) => seen.set(j, true),
                    Err(e) => {
                        let hash_ok = v.run_page_hash_ok(j, rp);
                        seen.set(j, hash_ok);
                        let kind = if hash_ok { P::Structure } else { P::Checksum };
                        sink.problem(kind, page_off(no), e.to_string());
                    }
                }
            }
        }

        // Slice CC (C6): its packed values, decoded (codec 1 only: a
        // codec-0 key page costs this one branch).
        if v.codec() != 0
            && let Some(c) = codec.as_deref_mut()
        {
            c.key_page(&v, at, page, gp, k, rd, sink, seen)?;
        }

        // Its large references.
        for i in 0..v.len() {
            if v.kind_at(i) == ValueKind::Large
                && let ValueLoc::Large(r) = v.value(i)
            {
                large.push(r);
            }
        }
        prev_next = Some(v.cont_next());
        if full.is_none() {
            v.entry_into(v.len() - 1, &mut last);
            have_last = true;
        }
        match full {
            Some(_) => o += 1,
            None => p = next,
        }
    }
    // IL9: the stream's last page ends padded (I7).
    walk.end_table(k, sink);
    if all_ok && (key_pages != u64::from(f.key_pages) || entries != f.entries) {
        sink.problem(
            P::Structure,
            None,
            format!(
                "the key pages are {key_pages} holding {entries} entries; the footer says {} \
                 holding {}",
                f.key_pages, f.entries
            ),
        );
    }
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records each call's page count; `append` is `1`.
    #[derive(Debug, Default)]
    struct Calls {
        runs: Vec<usize>,
        pages: Vec<PageBuf>,
    }

    impl PageSink for Calls {
        fn append(&mut self, page: &PageBuf) -> Result<()> {
            self.runs.push(1);
            self.pages.push(*page);
            Ok(())
        }

        fn append_pages(&mut self, pages: &[PageBuf]) -> Result<()> {
            self.runs.push(pages.len());
            self.pages.extend_from_slice(pages);
            Ok(())
        }

        fn finish(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Slice 049a (implementer's test): every byte of a flagged table's
    /// range-tombstone section, changed and resealed under the object's
    /// seed, is never a panic, through the Full open and through the
    /// shell's section read; an accepted section is canonical and matches
    /// its footer's totals. With entries and entry-free.
    #[test]
    fn every_resealed_section_byte_is_no_panic() {
        use crate::fs::SimFs;
        use crate::range_del::FragListBuilder;
        let id = ObjectIdentity {
            store_uuid: [7; 16],
            origin_shard: 0,
            object_id: 49,
            nonce: 0xA,
        };
        let k = gluon_simd::kernels();
        // 400 fragments of 20-byte bounds: records cross page boundaries.
        let mut lb = FragListBuilder::with_capacity(400, 800, 400 * 40);
        for i in 0..400u64 {
            let s = format!("r{i:06}.............a");
            let e = format!("r{i:06}.............b");
            let end = if i == 399 { None } else { Some(e.as_bytes()) };
            lb.push(s.as_bytes(), end, &[9_000 + 2 * i, 10 + i])
                .unwrap();
        }
        let list = Arc::new(lb.finish());
        for entries in [0u64, 30] {
            let mut b =
                Table2Builder::new(MemSink::default(), Table2Options::default(), id).unwrap();
            for i in 0..entries {
                b.add(format!("k{i:04}").as_bytes(), 5 + i, Kind::Value, b"v")
                    .unwrap();
            }
            b.range_dels(Arc::clone(&list)).unwrap();
            let (sink, meta) = b.finish().unwrap();
            let f = meta.footer.clone();
            let rd = f.rd.expect("flagged");
            let first = rd_first(&f).unwrap();
            assert!(rd.pages >= 2, "fixture: the stream crosses pages");
            let seed = id.seed();
            let mut flips: Vec<(usize, usize, u8)> = Vec::new();
            for pg in 0..rd.pages as usize {
                for at in (0..RD_STREAM + 64).chain(PAYLOAD_END - 64..PAYLOAD_END) {
                    flips.push((pg, at, 0x01));
                    flips.push((pg, at, 0x80));
                }
                for at in (RD_STREAM..PAYLOAD_END).step_by(7) {
                    flips.push((pg, at, 0xFF));
                }
            }
            for (pg, at, x) in flips {
                let mut pages = sink.pages.clone();
                let no = first + pg as u32;
                pages[no as usize][at] ^= x;
                seal(
                    &mut pages[no as usize],
                    id.object_id,
                    no,
                    PAGE_TYPE_RANGE_DEL,
                    seed,
                    k,
                );
                let fs = SimFs::new();
                fs.create_dir_all(Path::new("/d")).unwrap();
                let path = Path::new("/d/t.gtb");
                let mut w = fs.create(path).unwrap();
                for p in &pages {
                    w.append(p).unwrap();
                }
                w.sync().unwrap();
                drop(w);
                let dfs: Arc<dyn Fs> = Arc::new(fs.clone());
                let ctx = format!("entries {entries}: page {pg} byte {at:#x} ^ {x:#x}");
                let check = |l: &FragList| {
                    assert!(l.is_canonical(), "{ctx}: a non-canonical list accepted");
                    assert_eq!(
                        (l.len() as u64, l.seq_count(), l.key_bytes()),
                        (u64::from(rd.fragments), u64::from(rd.seqs), rd.key_bytes),
                        "{ctx}: totals"
                    );
                };
                match Table2::open(&dfs, path, meta.pages, id) {
                    Ok(t) => check(t.range_dels().expect("flagged")),
                    Err(Error::Corruption(_)) => {}
                    Err(e) => panic!("{ctx}: Full open: {e}"),
                }
                let file = fs.open(path).unwrap();
                let mut tail = Table2::read_tail(&*file, meta.pages, &id, k).unwrap();
                match Table2::read_section(&*file, &mut tail, k) {
                    Ok(()) => {
                        let t =
                            Table2::shell_of(tail, file, k, Arc::new(MetaPageStats::default()), 0)
                                .unwrap();
                        check(t.range_dels().expect("flagged"));
                    }
                    Err(Error::Corruption(_)) => {}
                    Err(e) => panic!("{ctx}: shell section: {e}"),
                }
            }
        }
    }

    /// Slice 038 follow-up: the group region reaches the sink in runs of
    /// at least `DRAIN_PAGES` pages, even when every group is one key page,
    /// and the bytes equal a page-at-a-time `MemSink` build's.
    #[test]
    fn the_group_region_reaches_the_sink_in_runs() {
        let id = ObjectIdentity {
            store_uuid: [7; 16],
            origin_shard: 0,
            object_id: 9,
            nonce: 3,
        };
        fn build<S: PageSink>(sink: S, id: ObjectIdentity) -> (S, Table2Meta) {
            let mut b = Table2Builder::new(sink, Table2Options::default(), id).unwrap();
            for i in 0..20_000u32 {
                let key = format!("key{i:08}");
                b.add(
                    key.as_bytes(),
                    1 + u64::from(i),
                    Kind::Value,
                    &[i as u8; 100],
                )
                .unwrap();
            }
            b.finish().unwrap()
        }
        let (calls, meta) = build(Calls::default(), id);
        let (mem, _) = build(MemSink::default(), id);
        assert!(calls.pages == mem.pages, "batched bytes differ");
        let group_pages = meta.footer.group_pages as usize;
        assert!(group_pages > 4 * DRAIN_PAGES, "{group_pages} group pages");
        // Every call before the one holding the group region's tail carries
        // at least DRAIN_PAGES pages.
        let mut seen = 0;
        for &r in &calls.runs {
            if seen + r >= group_pages {
                break;
            }
            assert!(r >= DRAIN_PAGES, "a run of {r} pages at page {seen}");
            seen += r;
        }
        // Plus the group tail and large region, the filter, the index
        // levels and the footer: a handful of calls.
        let calls_n = calls.runs.len();
        assert!(calls_n <= group_pages / DRAIN_PAGES + 8, "{calls_n} calls");
    }

    /// Slice 050 fix round (R1): the run sum of a shell's descent equals
    /// the bytewise sum, for every prefix of value heaps of 0..=600 bytes
    /// (level 0 pages hold at most 256 entries, 512 bytes) of random runs,
    /// all-255 runs included.
    #[test]
    fn sum_runs_equals_the_bytewise_sum() {
        let mut rng = crate::fs::SimRng::new(50);
        for len in 0..=600usize {
            let vh: Vec<u8> = (0..len)
                .map(|j| {
                    if len % 7 == 0 {
                        0xFF
                    } else {
                        (rng.next_u64() >> (8 * (j % 8))) as u8
                    }
                })
                .collect();
            for i in 0..=len / 2 + 2 {
                assert_eq!(
                    sum_runs(&vh, i),
                    sum_runs_scalar(&vh, i),
                    "len {len}, i {i}"
                );
            }
        }
    }

    /// Slice 050 fix round (R1): a key read in place ([`KeyRef`]) orders
    /// against another page's, and against whole bytes, exactly as the
    /// keys' bytes do: keys of 0..=40 bytes under shared and differing
    /// prefixes, on pages of different prefix lengths, every pair.
    #[test]
    fn key_refs_order_as_the_keys_bytes_do() {
        let id = ObjectIdentity {
            store_uuid: [7; 16],
            origin_shard: 0,
            object_id: 11,
            nonce: 5,
        };
        let mut rng = crate::fs::SimRng::new(7);
        let mut keys: Vec<Vec<u8>> = Vec::new();
        for g in 0..6u8 {
            // Each group shares a prefix of g × 3 bytes: pages of
            // different `cp`.
            let prefix: Vec<u8> = (0..3 * g).map(|j| b'a' + (j % 3)).collect();
            for _ in 0..120 {
                let len = rng.below(41) as usize;
                let mut k = prefix.clone();
                k.extend((0..len).map(|_| b"abc\x00\xff"[rng.below(5) as usize]));
                keys.push(k);
            }
        }
        keys.sort();
        keys.dedup();
        let c = BuilderConfig::default();
        let mut b = GroupBuilder::new(c, id).unwrap();
        for (i, k) in keys.iter().enumerate() {
            b.add(k, 1 + i as u64, Kind::Value, b"v").unwrap();
        }
        let r = b.finish().unwrap();
        let ctx = TableContext {
            object_id: id.object_id,
            seed: id.seed(),
            cutoffs: c.cutoffs().unwrap(),
            group_pages: r.group_pages,
            large_pages: r.large_pages,
            ilv: false,
            codec: crate::page::CodecContext::NONE,
        };
        let views: Vec<KeyPageView<'_>> = r
            .refs
            .iter()
            .map(|g| KeyPageView::parse(&r.pages[g.page as usize], g.page, &ctx).unwrap())
            .collect();
        assert!(views.len() >= 3, "{} key pages", views.len());
        let k = views[0].kernels();
        let entries: Vec<(KeyRef<'_>, Vec<u8>)> = views
            .iter()
            .flat_map(|v| (0..v.len()).map(move |i| (v.key_ref(i), v.entry(i).key)))
            .collect();
        assert_eq!(entries.len(), keys.len());
        for (a, ab) in &entries {
            assert_eq!(a.len(), ab.len());
            for (b, bb) in entries.iter().step_by(3) {
                let want = ab.cmp(bb);
                assert_eq!(a.cmp_with(b, k), want, "{ab:?} against {bb:?}");
                assert_eq!(a.cmp_with(&KeyRef::whole(bb), k), want);
                assert_eq!(KeyRef::whole(ab).cmp_with(b, k), want);
                assert_eq!(a.eq_with(b, k), want == Ordering::Equal);
            }
        }
    }

    /// Ruling R1's hint: exact, saturating, and no estimate for a footer
    /// of no entries.
    #[test]
    fn hint_groups_is_exact_and_saturates() {
        // 32 entries per group: 4,096 entries span 128 groups, plus one.
        assert_eq!(hint_groups(32 * 1000, 1000, 4096), 129);
        assert_eq!(hint_groups(32 * 1000, 1000, 4097), 130);
        // Nothing left: the group the scan stands in.
        assert_eq!(hint_groups(10, 3, 0), 1);
        assert_eq!(hint_groups(0, 3, 100), u64::MAX);
        assert_eq!(hint_groups(1, u32::MAX, u64::MAX), u64::MAX);
        assert_eq!(hint_groups(u64::MAX, 1, u64::MAX), 2);
    }

    /// Slice 048b review ruling 3 (red): a reverse seek on a **shell**
    /// whose key's versions continue (`CONT_NEXT`) past the held level 0
    /// page fails when crossing to the next level 0 page (here a flipped
    /// bit in it: `cross` is `Err`). After that error no `prev` returns an
    /// entry: each is `Ok(None)` or an error, as a forward `next` after an
    /// error returns none (048a: "an error ends the iteration"; the
    /// forward control below). A shell is only reachable inside the crate
    /// (`Table2::shell_of`), so this is a unit test; on a Full table the
    /// same seek's failure is a `load`, which clears the group first
    /// (`tests/rev_table.rs` pins that).
    #[test]
    fn no_prev_returns_an_entry_after_a_shell_reverse_seek_fails_crossing() {
        use crate::fs::SimFs;
        use crate::page::index::parse_index_page;
        let id = ObjectIdentity {
            store_uuid: [5; 16],
            origin_shard: 0,
            object_id: 21,
            nonce: 4,
        };
        let k = gluon_simd::kernels();
        // 1,000-byte keys (few separators per index page) around one hot
        // key whose 600 versions of 1,500 bytes (inline: C = O = 2,048)
        // span about 300 key pages: more than one level 0 page holds.
        let pad = |s: &str| {
            let mut key = s.as_bytes().to_vec();
            key.resize(1000, b'.');
            key
        };
        let o = Table2Options {
            groups: BuilderConfig {
                inline_max: 2048,
                old_inline_max: 2048,
                ..BuilderConfig::default()
            },
            ..Table2Options::default()
        };
        let mut b = Table2Builder::new(MemSink::default(), o, id).unwrap();
        for i in 0..40u64 {
            b.add(
                &pad(&format!("a{i:04}")),
                10_000 + i,
                Kind::Value,
                &[i as u8; 100],
            )
            .unwrap();
        }
        let hot = pad("h");
        for v in (0..600u64).rev() {
            b.add(&hot, 100 + v, Kind::Value, &[v as u8; 1500]).unwrap();
        }
        for i in 0..40u64 {
            b.add(
                &pad(&format!("z{i:04}")),
                20_000 + i,
                Kind::Value,
                &[i as u8; 100],
            )
            .unwrap();
        }
        let (sink, meta) = b.finish().unwrap();
        let mut pages = sink.pages;
        let f = &meta.footer;
        let ctx = IndexContext {
            object_id: id.object_id,
            seed: id.seed(),
            group_pages: f.group_pages,
            index_first: f.index_first,
            index_pages: f.index_pages,
            index_levels: f.index_levels,
        };
        // Index level 0's pages, in page order.
        let level0: Vec<(u32, crate::page::index::IndexPage)> = (f.index_first
            ..f.index_first + f.index_pages)
            .filter(|&no| pages[no as usize][0x09] == 0)
            .map(|no| {
                (
                    no,
                    parse_index_page(&pages[no as usize], no, 0, &ctx).unwrap(),
                )
            })
            .collect();
        // The level 0 page holding the hot key's first group; its last
        // entry continues into the next one.
        let j = level0
            .iter()
            .position(|(_, p)| p.entries().iter().any(|e| e.key == hot))
            .expect("test bug: no hot separator");
        assert!(
            level0[j].1.entries().last().unwrap().key == hot
                && level0[j].1.flags() & (1 << 3) != 0
                && j + 1 < level0.len(),
            "test bug: the hot key's chain does not cross level 0 page {}",
            level0[j].0
        );
        let bad = level0[j + 1].0;
        pages[bad as usize][0x200] ^= 0x10;
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/d")).unwrap();
        let path = Path::new("/d/t.gtb");
        let mut w = fs.create(path).unwrap();
        for p in &pages {
            w.append(p).unwrap();
        }
        w.sync().unwrap();
        drop(w);
        let file = fs.open(path).unwrap();
        let tail = Table2::read_tail(&*file, meta.pages, &id, k).unwrap();
        let t = Table2::shell_of(tail, file, k, Arc::new(MetaPageStats::default()), 0).unwrap();
        assert!(t.is_shell());
        fn after<C: Table2Cache + ?Sized>(
            it: &mut Table2Iter<'_, C>,
            hot: &[u8],
            out: &mut Vec<String>,
            how: &str,
        ) {
            match it.seek_for_prev(hot) {
                Err(Error::Corruption(_)) => {}
                other => {
                    out.push(format!(
                        "{how}: test bug: seek_for_prev(hot) gave {:?}, want Corruption",
                        other.map(|()| "Ok")
                    ));
                    return;
                }
            }
            for n in 0..5 {
                // `Ok(None)` and errors are both right.
                if let Ok(Some(e)) = it.prev() {
                    out.push(format!(
                        "{how}: prev {n} after the failed seek_for_prev returned an entry \
                         (seq {})",
                        e.seq
                    ));
                    return;
                }
            }
        }
        fn forward<C: Table2Cache + ?Sized>(
            it: &mut Table2Iter<'_, C>,
            hot: &[u8],
            out: &mut Vec<String>,
            how: &str,
        ) {
            if let Err(e) = it.seek(hot) {
                out.push(format!("{how}: test bug: forward seek(hot): {e}"));
                return;
            }
            let mut failed = false;
            for _ in 0..10_000 {
                match it.next() {
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            if !failed {
                out.push(format!(
                    "{how}: test bug: forward: no error at the bad page"
                ));
                return;
            }
            for n in 0..5 {
                if let Ok(Some(e)) = it.next() {
                    out.push(format!(
                        "{how}: forward: next {n} after the error returned an entry (seq {})",
                        e.seq
                    ));
                    return;
                }
            }
        }
        let mut out = Vec::new();
        after(&mut t.iter(), &hot, &mut out, "direct");
        let mut cache = PageCache::new();
        after(&mut t.iter_cached(&mut cache), &hot, &mut out, "cached");
        forward(&mut t.iter(), &hot, &mut out, "direct");
        let mut cache = PageCache::new();
        forward(&mut t.iter_cached(&mut cache), &hot, &mut out, "cached");
        assert!(
            out.is_empty(),
            "level 0 page {bad} flipped:\n  {}",
            out.join("\n  ")
        );
    }
}
