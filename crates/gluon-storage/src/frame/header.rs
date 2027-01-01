//! The 16 bytes in front of a frame, and its first page as a whole.
//!
//! ```text
//! 0   u64  XXH3-64 of byte 8 of the frame to the end of its first page
//! 8   u16  stored bytes of the key block, which follows the header
//! 10  u16  bits 0-14: its unpacked bytes, 1..=16,384; bit 15: it is packed
//! 12  u8   slot of the dictionary of the value blocks, 0 for none
//! 13  u8   flags, 0
//! 14  u16  0
//! ```
//!
//! The seed of the checksum is the object seed XOR the frame's place in units,
//! so a frame of another table, or from another place, fails. The checksum
//! covers everything in the page behind it: free room and the start of an end
//! value too. What lies in front of the frame belongs to the frame before it.

use gluon_simd::Kernels;

use crate::coding::{get_u16, get_u64, xxh3};
use crate::compress::{TableDict, unpack_block_append};
use crate::error::{Error, Result, Unknown};
use crate::page::{MAX_DICTS, PAGE_SIZE, PageBuf, count_check};

use super::{KEYS_RAW, UNIT, corrupt};

/// Bytes of the header.
pub(crate) const LEN: usize = 16;
const PACKED: u16 = 1 << 15;

/// What a header says, once its frame's first page was checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Head {
    /// The checksum. The same one at the same place: the same bytes.
    pub sum: u64,
    /// The dictionary slot of the value blocks; 0: none.
    pub dict: u8,
    /// Where the first value block starts, counted from the start of the page.
    pub values_at: usize,
}

/// Where in its page a frame at place `at` of the file starts.
fn start_of(at: u64) -> Option<usize> {
    let start = (at % PAGE_SIZE as u64) as usize;
    (start.is_multiple_of(UNIT) && start + LEN < PAGE_SIZE).then_some(start)
}

fn checksum(page: &PageBuf, start: usize, at: u64, object_seed: u64, k: &Kernels) -> u64 {
    let seed = object_seed ^ (at / UNIT as u64);
    let b = &page[start + 8..];
    match b.first_chunk() {
        // Nearly every frame starts with its page.
        Some(whole) => k.xxh3_4088(whole, seed),
        None => xxh3(b, seed),
    }
}

/// Writes the header but its checksum, and the key block: `stored`, which
/// unpacks to `raw` bytes and is packed if it is shorter. The frame starts at
/// place `at` of the file, in `page`. Returns where the first value block goes.
pub(crate) fn put(
    page: &mut PageBuf,
    at: u64,
    stored: &[u8],
    raw: usize,
    dict: u8,
) -> Result<usize> {
    let bad = || Error::InvalidArgument("frame: a key block that does not fit".into());
    let start = start_of(at).ok_or_else(bad)?;
    if stored.is_empty() || stored.len() > raw || raw > KEYS_RAW {
        return Err(bad());
    }
    let keys = start + LEN;
    let end = keys + stored.len();
    page.get_mut(keys..end)
        .ok_or_else(bad)?
        .copy_from_slice(stored);
    let packed = if stored.len() < raw { PACKED } else { 0 };
    // Both lengths are at most 16,384.
    page[start + 8..start + 10].copy_from_slice(&(stored.len() as u16).to_le_bytes());
    page[start + 10..start + 12].copy_from_slice(&(raw as u16 | packed).to_le_bytes());
    page[start + 12..keys].copy_from_slice(&[dict, 0, 0, 0]);
    Ok(end)
}

/// Writes the checksum, once the page is complete up to its end.
pub(crate) fn seal(page: &mut PageBuf, at: u64, object_seed: u64, k: &Kernels) -> Result<()> {
    let start = start_of(at)
        .ok_or_else(|| Error::InvalidArgument("frame: no frame can start here".into()))?;
    let sum = checksum(page, start, at, object_seed, k);
    page[start..start + 8].copy_from_slice(&sum.to_le_bytes());
    Ok(())
}

/// Whether the checksum of the frame at place `at` of the file, whose first page is
/// `page`, is right.
pub(crate) fn sum_ok(page: &PageBuf, at: u64, object_seed: u64, k: &Kernels) -> bool {
    start_of(at).is_some_and(|s| checksum(page, s, at, object_seed, k) == get_u64(page, s))
}

/// Checks the frame at place `at` of the file, whose first page is `page`, and
/// replaces what `keys` holds with its unpacked key block. `no_dict`: what
/// unpacks a block without a dictionary.
///
/// The key block itself is not checked here (`KeyBlock::parse`), nor whether
/// the table has the dictionary.
pub(crate) fn open(
    page: &PageBuf,
    at: u64,
    object_seed: u64,
    no_dict: &TableDict,
    k: &Kernels,
    keys: &mut Vec<u8>,
) -> Result<Head> {
    count_check();
    let bad = |m: &str| corrupt(format!("byte {at}: {m}"));
    let start = start_of(at).ok_or_else(|| bad("no frame can start here"))?;
    let sum = checksum(page, start, at, object_seed, k);
    if sum != get_u64(page, start) {
        return Err(bad("checksum"));
    }
    let h = &page[start..start + LEN];
    if h[13] != 0 {
        let u = Unknown {
            what: "frame flags",
            found: h[13].into(),
            supported: 0,
        };
        return Err(u.error());
    }
    let (stored, raw) = (usize::from(get_u16(h, 8)), get_u16(h, 10));
    let (packed, raw) = (raw & PACKED != 0, usize::from(raw & !PACKED));
    let dict = h[12];
    if get_u16(h, 14) != 0 || usize::from(dict) > MAX_DICTS {
        return Err(bad("the header"));
    }
    let fits = if packed { stored < raw } else { stored == raw };
    if stored == 0 || raw > KEYS_RAW || !fits {
        return Err(bad("the lengths of the key block"));
    }
    let values_at = start + LEN + stored;
    let block = page
        .get(start + LEN..values_at)
        .ok_or_else(|| bad("the key block passes the page"))?;
    keys.clear();
    if packed {
        unpack_block_append(block, raw, no_dict, keys)?;
    } else {
        keys.extend_from_slice(block);
    }
    Ok(Head {
        sum,
        dict,
        values_at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::ValueEncoder;

    const SEED: u64 = 0x1234_5678_9ABC;

    fn open_at(page: &PageBuf, at: u64, seed: u64) -> Result<(Head, Vec<u8>)> {
        let mut keys = vec![9; 3];
        let k = gluon_simd::kernels();
        let h = open(page, at, seed, &TableDict::none(), k, &mut keys)?;
        Ok((h, keys))
    }

    fn page(at: u64, stored: &[u8], raw: usize, dict: u8) -> PageBuf {
        let mut p = [0xA5; PAGE_SIZE];
        put(&mut p, at, stored, raw, dict).unwrap();
        seal(&mut p, at, SEED, gluon_simd::kernels()).unwrap();
        p
    }

    fn damaged(r: Result<(Head, Vec<u8>)>, what: &str) {
        match r {
            Err(Error::Corruption(m)) => assert!(m.contains(what), "{m}, not {what}"),
            other => panic!("{what}: {other:?}"),
        }
    }

    /// Every field where the format says, at the start of a page and behind the
    /// tail of an end value, with a key block that is packed and one that is not.
    #[test]
    fn a_header_and_its_key_block_come_back() {
        let raw = b"user/user/user/user/user/".repeat(40);
        let mut packed = Vec::new();
        let mut enc = ValueEncoder::new().unwrap();
        assert!(enc.pack_block(&raw, None, raw.len() / 2, &mut packed));
        for at in [0, 3 * 4096, (1 << 40) + 4096 + 2048] {
            let start = (at % 4096) as usize;
            for (stored, dict) in [(&packed[..], 8), (&raw[..], 0)] {
                let p = page(at, stored, raw.len(), dict);
                let bit = if stored.len() < raw.len() { 1 << 15 } else { 0 };
                assert_eq!(usize::from(get_u16(&p, start + 8)), stored.len());
                assert_eq!(get_u16(&p, start + 10), raw.len() as u16 | bit);
                assert_eq!(p[start + 12..start + 16], [dict, 0, 0, 0]);
                let sum = xxh3(&p[start + 8..], SEED ^ (at / 16));
                assert_eq!(get_u64(&p, start), sum);
                let (h, keys) = open_at(&p, at, SEED).unwrap();
                assert_eq!(keys, raw);
                let values_at = start + LEN + stored.len();
                let want = Head {
                    sum,
                    dict,
                    values_at,
                };
                assert_eq!(h, want);
            }
        }
    }

    #[test]
    fn a_frame_of_another_place_or_table_or_with_any_byte_changed_is_refused() {
        let at = 5 * 4096 + 64;
        let mut p = page(at, &[7; 90], 90, 0);
        damaged(open_at(&p, at + 4096, SEED), "checksum");
        damaged(open_at(&p, at, SEED + 1), "checksum");
        for i in (64..4096).step_by(7).chain([4095]) {
            p[i] ^= 1;
            damaged(open_at(&p, at, SEED), "checksum");
            p[i] ^= 1;
        }
        // What lies in front is another frame's.
        p[63] ^= 1;
        open_at(&p, at, SEED).unwrap();
        damaged(open_at(&p, at + 8, SEED), "no frame can start");
        damaged(open_at(&p, 4096 - 16, SEED), "no frame can start");
    }

    /// Fields that cannot be, under a checksum that holds.
    #[test]
    fn a_header_that_breaks_a_rule_is_refused() {
        let good = page(0, &[7; 90], 90, 0);
        let with = |at: usize, b: &[u8]| {
            let mut p = good;
            p[at..at + b.len()].copy_from_slice(b);
            seal(&mut p, 0, SEED, gluon_simd::kernels()).unwrap();
            open_at(&p, 0, SEED)
        };
        let lens = |stored: u16, raw: u16| {
            let (a, z) = (stored.to_le_bytes(), raw.to_le_bytes());
            with(8, &[a[0], a[1], z[0], z[1]])
        };
        let what = "the lengths of the key block";
        damaged(lens(0, 0), what);
        damaged(lens(0, PACKED | 90), what);
        damaged(lens(90, 91), what);
        damaged(lens(90, PACKED | 90), what);
        damaged(lens(90, PACKED | (KEYS_RAW as u16 + 1)), what);
        damaged(lens(4081, 4081), "passes the page");
        // It says that it is packed, and does not unpack.
        assert!(matches!(lens(90, PACKED | 500), Err(Error::Corruption(_))));
        damaged(with(12, &[9]), "the header");
        damaged(with(14, &[1]), "the header");
        damaged(with(15, &[1]), "the header");
        match with(13, &[1]) {
            Err(Error::UnsupportedVersion { what, found, .. }) => {
                assert_eq!((what, found), ("frame flags", 1));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn what_does_not_fit_is_not_written() {
        let mut p = [0; PAGE_SIZE];
        assert_eq!(put(&mut p, 0, &[1; 4080], 4080, 0).unwrap(), PAGE_SIZE);
        for (at, len, raw) in [
            (0, 4081, 4081),
            (16, 4080, 4080),
            (0, 0, 1),
            (0, 2, 1),
            (0, 9, KEYS_RAW + 1),
            (8, 9, 9),
            (4080, 1, 1),
        ] {
            let r = put(&mut p, at, &vec![1; len], raw, 0);
            assert!(r.is_err(), "{at} {len} {raw}");
        }
        assert!(seal(&mut p, 4080, SEED, gluon_simd::kernels()).is_err());
    }
}
