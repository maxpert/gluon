//! The filter pages (`GF2`) of a table.

use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use gluon_simd::Kernels;

use super::cached::ReadCache;
use super::cached::{MetaClass, Shell, meta_priority};
use super::footer::{FILTER_HASH_XXH3, Footer};
use super::pages::*;
use super::sink::KeyHashes;
use crate::coding::{get_u16, get_u32};
use crate::error::Result;
use crate::fs::ReadableFile;
use crate::pipeline::point::{ReadScratch, recycle, recycle_into};
use crate::planted::{Canary, planted};

/// `GF2` slots per page per plane: a page holds `126 × planes` slots.
pub const FILTER_SLOTS_PER_PLANE: u32 = 126;
/// Filter density by default: 11 bits per key (10 bits gave 1.27%
/// false positives). Stored per table (`F_FILTER_MILLIBITS`), so tables
/// written before keep their density.
pub const DEFAULT_FILTER_MILLIBITS_PER_KEY: u32 = 11_000;

/// Probe salts, as in the Parquet split-block Bloom filter.
pub const SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

/// Block a hash probes: `((h >> 32) × n_blocks) >> 32`.
#[inline]
pub(crate) fn block_of(h: u64, n_blocks: u32) -> u32 {
    (((h >> 32) * u64::from(n_blocks)) >> 32) as u32
}

/// The eight probe masks of a hash, one per word.
#[inline]
pub(crate) fn masks(h: u64) -> [u32; 8] {
    let x = h as u32;
    let mut m = [0u32; 8];
    for (mi, salt) in m.iter_mut().zip(SALT) {
        *mi = 1 << (x.wrapping_mul(salt) >> 27);
    }
    m
}

/// The `GF2` pages of one plane over the hashes `hashes` gives (not
/// sealed): block `b` is slot `b mod 126` of page `b / 126`, its 8 words
/// little-endian, so each slot's 32 bytes are the block's bytes.
pub(crate) fn filter_pages(n_blocks: u32, hashes: &mut KeyHashes<'_>) -> Vec<PageBuf> {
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
            let v = get_u32(page, o) | m;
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
pub(crate) const G_SLOTS_AT: usize = 0x20;

/// Verifies `GF2` filter page `q` of plane `p` (logical page
/// `filter_first + p × filter_pages_per_plane + q`), held as `b`: its
/// trailer, layout, hash, `planes`, `plane`, `n_blocks`, `first_block = q
/// S`, `slots = min(S, n_blocks − first_block)`, and zeros in the reserved
/// bytes, the unused slots and up to `0xFE8`. The per-page part of
/// [`check_filter`], which a shell runs on each filter page it reads.
pub(crate) fn check_filter_page(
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
        && get_u32(b, G_N_BLOCKS) == f.filter_blocks
        && get_u32(b, G_FIRST_BLOCK) == first
        && u32::from(get_u16(b, G_SLOTS)) == slots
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

/// Verifies every `GF2` page of the footer's planes: its trailer, layout,
/// hash, `planes`, `plane`, `n_blocks`, `first_block = q × S`, `slots = min(S,
/// n_blocks − first_block)`, and zeros in the reserved bytes, the unused slots
/// and up to `0xFE8`.
pub(crate) fn check_filter(f: &Footer, mp: &[PageBuf], seed: u64, k: &Kernels) -> Result<()> {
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

/// Whether the filter `mp` (its pages first, verified) of the table with
/// footer `f` may hold a key of hash `hash`.
#[inline(always)]
pub(crate) fn filter_may_contain(f: &Footer, mp: &[PageBuf], hash: u64) -> bool {
    // An entry-free table has no filter, and no key.
    if f.entries == 0 {
        return false;
    }
    let planes = u32::from(f.filter_planes);
    let words = 8 / planes as usize;
    let per = FILTER_SLOTS_PER_PLANE * planes;
    let blk = block_of(hash, f.filter_blocks);
    let (q, s) = (blk / per, (blk % per) as usize);
    let m = masks(hash);
    for p in 0..planes {
        // `open` checked every page of every plane.
        let Some(page) = mp.get((p * f.filter_pages_per_plane + q) as usize) else {
            return true;
        };
        let at = G_SLOTS_AT + 4 * words * s;
        for w in 0..words {
            if get_u32(page, at + 4 * w) & m[p as usize * words + w] == 0 {
                return false;
            }
        }
    }
    true
}

/// The paged filter probe of a shell of the table with this footer, file and
/// seed.
pub(crate) fn paged_may_contain<C: ReadCache + ?Sized>(
    (f, file, seed, k): (&Footer, &dyn ReadableFile, u64, &Kernels),
    sh: &Shell,
    hash: u64,
    cache: &mut C,
    sc: &mut ReadScratch<'_>,
) -> Result<bool> {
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
                let pg = sc.read_frame(file, no, cache.frames())?;
                if let Err(e) = check_filter_page(f, pg.bytes(), p, q, seed, k) {
                    recycle(pg);
                    return Err(e);
                }
                sh.stats.reads.fetch_add(1, AtomicOrdering::Relaxed);
                if let Some(old) =
                    cache.insert_meta(id, no, MetaClass::Filter, Arc::clone(&pg), meta_priority())
                {
                    recycle_into(old, cache.frames());
                }
                pg
            }
        };
        let at = G_SLOTS_AT + 4 * words * s;
        let hit =
            (0..words).all(|w| get_u32(page.bytes(), at + 4 * w) & m[p as usize * words + w] != 0);
        recycle(page);
        if !hit {
            return Ok(false);
        }
    }
    Ok(true)
}
