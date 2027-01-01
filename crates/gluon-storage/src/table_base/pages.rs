//! What every page of a table file has in common: its size, its trailer, the
//! checksum over it, and the identity of the object it belongs to.

use std::path::PathBuf;

use gluon_simd::Kernels;

use crate::coding::{SEED_FILE, get_u16, get_u32, get_u64, xxh3};
use crate::error::{Error, Result};
use crate::fs::ReadableFile;

/// Bytes in a page.
pub const PAGE_SIZE: usize = 4096;
/// End of a page's payload: the trailer starts here.
pub const PAYLOAD_END: usize = 0xFE8;

/// One page's bytes.
pub type PageBuf = [u8; PAGE_SIZE];

/// `page_type` of a `GF2` filter page.
pub const PAGE_TYPE_FILTER: u8 = 3;
/// `page_type` of the footer page.
pub const PAGE_TYPE_FOOTER: u8 = 6;

/// `page_type` of a range-tombstone section page.
pub const PAGE_TYPE_RANGE_DEL: u8 = 9;

/// `page_type` of a page of the note.
pub const PAGE_TYPE_NOTE: u8 = 10;
/// The most record bytes one page of the note holds: `used` is in `1..=4,064`
/// (`0x008..0xFE8`).
pub const NOTE_USED_MAX: usize = 4064;

/// What binds a page to one incarnation of one object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectIdentity {
    pub store_uuid: [u8; 16],
    pub origin_shard: u32,
    pub object_id: u64,
    pub nonce: u64,
}

impl ObjectIdentity {
    /// `object_seed` = XXH3-64(`store_uuid` ‖ `origin_shard` ‖ `object_id`
    /// ‖ `nonce`, little-endian, seed = `SEED_FILE`).
    pub fn seed(&self) -> u64 {
        let mut b = [0u8; 36];
        b[0..16].copy_from_slice(&self.store_uuid);
        b[16..20].copy_from_slice(&self.origin_shard.to_le_bytes());
        b[20..28].copy_from_slice(&self.object_id.to_le_bytes());
        b[28..36].copy_from_slice(&self.nonce.to_le_bytes());
        xxh3(&b, SEED_FILE)
    }
}

/// The codec of packed blocks.
pub(crate) const CODEC_SIMDLZ: u8 = crate::compress::Codec::Simdlz as u8;

/// The bit of the footer's `codec_mask` set when some block is
/// packed: bit `n` stands for codec `n`.
pub const CODEC_MASK_SIMDLZ: u8 = 1 << CODEC_SIMDLZ;

/// The most dictionaries a table's directory holds.
pub const MAX_DICTS: usize = 8;

/// Whether no page of this version carries codec byte `c`.
#[inline(always)]
pub(crate) fn unknown_codec(c: u8) -> bool {
    c != 0 && c != CODEC_SIMDLZ
}

/// Trailer fields.
pub(crate) const T_OBJECT_ID: usize = 0xFE8;
pub(crate) const T_PAGE_NO: usize = 0xFF0;
pub(crate) const T_PAGE_TYPE: usize = 0xFF4;
pub(crate) const T_CODEC: usize = 0xFF5;
pub(crate) const T_RESERVED: usize = 0xFF6;
pub(crate) const T_CHECKSUM: usize = 0xFF8;

pub(crate) fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("table: {}", msg.into()))
}

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("table: {}", msg.into()))
}

pub(crate) fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A page of zeros: the right-hand side of the zero checks.
static ZEROS: PageBuf = [0u8; PAGE_SIZE];

/// Whether `b` (at most a page) is all zero, by the kernels' `mismatch`.
pub(crate) fn zero(k: &Kernels, b: &[u8]) -> bool {
    match ZEROS.get(..b.len()) {
        Some(z) => k.mismatch(b, z) == b.len(),
        None => b.iter().all(|&x| x == 0),
    }
}

/// Writes the common trailer and the object-seeded checksum, by K1 at 4,088
/// bytes.
pub(crate) fn seal(
    b: &mut PageBuf,
    object_id: u64,
    page_no: u32,
    page_type: u8,
    seed: u64,
    k: &Kernels,
) {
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
pub(crate) fn check_trailer(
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
    if sum != get_u64(b, T_CHECKSUM) {
        return Err(corrupt(format!("{what} at {page_no}: checksum mismatch")));
    }
    if get_u64(b, T_OBJECT_ID) != object_id {
        return Err(corrupt(format!("{what} at {page_no}: wrong object_id")));
    }
    if get_u32(b, T_PAGE_NO) != page_no {
        return Err(corrupt(format!("{what} at {page_no}: wrong page_no")));
    }
    if b[T_PAGE_TYPE] != page_type {
        return Err(corrupt(format!(
            "{what} at {page_no}: page_type {} is not {page_type}",
            b[T_PAGE_TYPE]
        )));
    }
    if b[T_CODEC] != 0 || get_u16(b, T_RESERVED) != 0 {
        return Err(corrupt(format!(
            "{what} at {page_no}: codec or reserved non-zero"
        )));
    }
    Ok(())
}

/// Whether page `b`'s trailer names it page `page_no` of object `object_id`
/// with type `page_type`, whatever its checksum says (repair tells a
/// damaged page of a section by it).
pub(crate) fn trailer_names(b: &PageBuf, object_id: u64, page_no: u32, page_type: u8) -> bool {
    get_u64(b, T_OBJECT_ID) == object_id
        && get_u32(b, T_PAGE_NO) == page_no
        && b[T_PAGE_TYPE] == page_type
}

/// Whether `b` is a sealed page of type `page_type`, page `page_no` of the
/// object `(object_id, seed)`: the trailer rule every sealed page passes
/// (checksum, object id, page number, type, zero codec and reserved bytes).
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

/// The page type of `b` if it is a sealed page `page_no` of the object
/// `(object_id, seed)`, whatever its type.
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

/// Whether sealed page `b`'s trailer checksum verifies under `seed` (K1).
pub(crate) fn sealed_ok(b: &PageBuf, seed: u64, k: &Kernels) -> bool {
    b.first_chunk::<T_CHECKSUM>()
        .is_some_and(|c| k.xxh3_4088(c, seed) == get_u64(b, T_CHECKSUM))
}

/// `e` naming the table file it was read from: a page parse does not know its
/// file. Only ever called on an error.
#[cold]
pub(crate) fn in_table(e: Error, file: &dyn ReadableFile, object_id: u64) -> Error {
    e.in_file(|| {
        let name = || PathBuf::from(format!("{object_id:016x}.gtb"));
        file.path().unwrap_or_else(name)
    })
}

thread_local! {
    /// Page verifications (K1 and K4) run on this thread:
    /// `crate::table_base::counters::page_checks`.
    static CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one page verification on this thread.
#[inline]
pub(crate) fn count_check() {
    CHECKS.with(|c| c.set(c.get() + 1));
}

/// Page verifications run on this thread so far.
pub(crate) fn checks() -> u64 {
    CHECKS.with(std::cell::Cell::get)
}

/// The last two pages of the table `file` of `pages` pages, unchecked, in one
/// read.
pub(crate) fn read_last(file: &dyn ReadableFile, pages: u32) -> Result<[PageBuf; 2]> {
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
    Ok(b)
}
