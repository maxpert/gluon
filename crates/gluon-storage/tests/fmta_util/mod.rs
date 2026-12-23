//! Which refusal a sealed page or footer gets. A page whose
//! seal verifies (checksum, `object_id`, `page_no`, `page_type`) and that
//! holds a version, layout byte, codec or flag no page of this build has is
//! [`Error::UnsupportedVersion`], whatever else is wrong with it; every
//! other refusal is `Corruption`.
//!
//! "Unknown" is a value this build never writes on any page: layout other
//! than 2, footer version other than 3, trailer codec other than 0 and 4,
//! page flag bits 9 and up, footer flag bits 2 and up, `codec_mask` bits
//! other than 4. Codec 1 (retired) and codecs 2 and 3 (reserved) are among
//! them. A known value in the wrong place (codec 4 on a footer, `FLAG_ILV`
//! on an index page) stays `Corruption`.
//!
//! Included with `#[path]` by the page judges, so it uses nothing of theirs.

#![allow(dead_code)]

use gluon_storage::Error;
use gluon_storage::page::PageBuf;

fn u16_at(b: &PageBuf, at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &PageBuf, at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &PageBuf, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The codec bytes this build writes: none, and simdlz.
pub fn known_codec(c: u8) -> bool {
    c == 0 || c == 4
}

/// Whether the common trailer verifies.
pub fn sealed(b: &PageBuf, page_no: u32, object_id: u64, seed: u64, page_type: u8) -> bool {
    xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], seed) == u64_at(b, 0xFF8)
        && u64_at(b, 0xFE8) == object_id
        && u32_at(b, 0xFF0) == page_no
        && b[0xFF4] == page_type
}

/// Whether the key page (`page_type` 1) or index page (2) `b` is a newer
/// build's.
pub fn newer_page(b: &PageBuf, page_no: u32, object_id: u64, seed: u64, page_type: u8) -> bool {
    sealed(b, page_no, object_id, seed, page_type)
        && (b[0] != 2 || !known_codec(b[0xFF5]) || u16_at(b, 0x02) >> 9 != 0)
}

/// Whether the footer page `b` of an object of `pages` pages is a newer
/// build's.
pub fn newer_footer(b: &PageBuf, pages: u32, object_id: u64, seed: u64) -> bool {
    sealed(b, pages.wrapping_sub(1), object_id, seed, 6)
        && b[..8] == *b"GLUONTB2"
        && (u32_at(b, 0x08) != 3
            || u32_at(b, 0x0C) & !0b11 != 0
            || !known_codec(b[0xFF5])
            || b[0xF1] & !(1 << 4) != 0)
}

pub fn is_unsupported(e: &Error) -> bool {
    matches!(e, Error::UnsupportedVersion { .. })
}

/// Asserts that the refusal `e` is `UnsupportedVersion` if `newer`, else
/// `Corruption`.
#[track_caller]
pub fn check_refusal(e: &Error, newer: bool, what: &str) {
    let ok = if newer {
        is_unsupported(e)
    } else {
        matches!(e, Error::Corruption(_))
    };
    assert!(
        ok,
        "{what}: refused, but not with {}: {e:?}",
        if newer {
            "UnsupportedVersion (sealed, and newer than this build)"
        } else {
            "Corruption"
        }
    );
}
