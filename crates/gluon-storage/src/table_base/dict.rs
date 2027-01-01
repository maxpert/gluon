//! The dictionaries of a table.

use gluon_simd::Kernels;

use super::footer::{DictEntry, Footer};
use super::pages::*;
use crate::error::Result;
use crate::fs::ReadableFile;

/// A dictionary's pages `buf` (whole pages from its first) against its
/// directory entry `d`: the bytes from its `len` to its page boundary are
/// zero, and XXH3-64(its `len` bytes, `SEED_FILE`) is its `dict_id`. On a
/// failure, the failing page relative to the dictionary's first (the zero
/// tail's page, or the first page for a hash mismatch, which names no page)
/// and why.
pub(crate) fn check_dict_bytes(
    buf: &[u8],
    d: &DictEntry,
    k: &Kernels,
) -> std::result::Result<(), (u32, &'static str)> {
    let len = d.len as usize;
    let (Some(bytes), Some(tail)) = (buf.get(..len), buf.get(len..)) else {
        return Err((0, "its pages are shorter than its len"));
    };
    if !zero(k, tail) {
        // The tail lies in the last page (the footer bounds `len` by 65,535).
        return Err((
            (len.saturating_sub(1) / PAGE_SIZE) as u32,
            "a non-zero byte past its len bytes",
        ));
    }
    if crate::coding::xxh3(bytes, crate::coding::SEED_FILE) != d.dict_id {
        return Err((0, "its bytes do not hash to its dict_id"));
    }
    Ok(())
}

/// Reads and checks dictionary `slot` of the table with footer `f` in `file`.
pub(crate) fn read_dict(
    file: &dyn ReadableFile,
    f: &Footer,
    slot: u16,
    k: &Kernels,
) -> Result<crate::compress::TableDict> {
    let c = &f.codec;
    let Some(d) = usize::from(slot)
        .checked_sub(1)
        .and_then(|i| c.dicts.get(i))
    else {
        return Err(invalid(format!(
            "load_dict: slot {slot} is not in 1..={}",
            c.dicts.len()
        )));
    };
    // The footer bounded `len` by 65,535 and the entry inside the region, the tiling
    // the region inside the table: at most 16 pages.
    let len = d.len as usize;
    let pages = len.div_ceil(PAGE_SIZE);
    let first = u64::from(c.dict_first) + u64::from(d.first);
    let mut buf = vec![0u8; pages * PAGE_SIZE];
    file.read_exact_at(first * PAGE_SIZE as u64, &mut buf)?;
    // A zero tail, and the id is the bytes' XXH3-64.
    check_dict_bytes(&buf, d, k)
        .map_err(|(_, m)| corrupt(format!("dictionary slot {slot}: {m}")))?;
    buf.truncate(len);
    crate::compress::TableDict::new(&buf)
}
