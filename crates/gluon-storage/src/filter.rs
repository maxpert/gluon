//! `GF1` split-block Bloom filter: design §6.5, as amended by m0-plan §P3.
//!
//! ```text
//! 0x00 u8 layout = 1   0x01 u8 hash = 1 (XXH3-64, SEED_TABLE)   0x02 u16 0
//! 0x04 u32 n_blocks (>= 1)   0x08 56 zero bytes
//! 0x40 n_blocks x 32 bytes; each block is 8 little-endian u32 words
//! ```
//!
//! A key with hash `h` sets, in block `((h >> 32) * n_blocks) >> 32`, bit
//! `(h as u32).wrapping_mul(SALT[i]) >> 27` of word `i`, for each `i < 8`.
//! Insertion is a bit OR, so the bytes do not depend on insertion order.

use crate::coding::{get_u16, get_u32};
use crate::error::{Error, Result};

/// Default filter density: 11 bits per key (slice 051, B1).
pub const DEFAULT_MILLIBITS_PER_KEY: u32 = 11_000;

/// Probe salts, as in the Parquet split-block Bloom filter (design §6.5).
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

const HEADER_LEN: usize = 0x40;
const BLOCK_LEN: usize = 32;
const LAYOUT_V1: u8 = 0x01;
const HASH_XXH3_TABLE: u8 = 0x01;

/// `n_blocks = max(1, ceil(n_keys * millibits_per_key / 256_000))`.
///
/// Saturates at `u32::MAX` (a filter far beyond any table this engine
/// writes).
pub fn filter_blocks(n_keys: u64, millibits_per_key: u32) -> u32 {
    let bits = u128::from(n_keys) * u128::from(millibits_per_key);
    let n = bits.div_ceil(256_000).max(1);
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Block a hash probes.
#[inline]
fn block_of(hash: u64, n_blocks: u32) -> usize {
    (((hash >> 32) * u64::from(n_blocks)) >> 32) as usize
}

/// The eight probe masks of a hash, one per word.
#[inline]
fn masks(hash: u64) -> [u32; 8] {
    let x = hash as u32;
    let mut m = [0u32; 8];
    for (mi, salt) in m.iter_mut().zip(SALT) {
        *mi = 1 << (x.wrapping_mul(salt) >> 27);
    }
    m
}

/// Encodes a `GF1` filter over `hashes`, one `key_hash` per distinct user
/// key; `n_keys` is `hashes.len()`.
pub fn build_filter(hashes: &[u64], millibits_per_key: u32) -> Vec<u8> {
    build_filter_iter(hashes.len(), hashes.iter().copied(), millibits_per_key)
}

/// As [`build_filter`], over the `n_keys` hashes `hashes` yields. The
/// bytes are [`build_filter`]'s.
pub(crate) fn build_filter_iter(
    n_keys: usize,
    hashes: impl Iterator<Item = u64>,
    millibits_per_key: u32,
) -> Vec<u8> {
    let mut f = FilterBuilder::new(n_keys, millibits_per_key);
    hashes.for_each(|h| f.add(h));
    f.finish()
}

/// A `GF1` filter being built for a known number of keys, one hash at a
/// time (slice 028). It sets the bits in the encoded buffer itself, so a
/// build holds the filter once and no list of hashes; given the same
/// hashes in any order it makes [`build_filter`]'s bytes.
#[derive(Debug)]
pub(crate) struct FilterBuilder {
    out: Vec<u8>,
    nb: u32,
    added: usize,
}

impl FilterBuilder {
    /// A filter sized for `n_keys` keys.
    pub(crate) fn new(n_keys: usize, millibits_per_key: u32) -> Self {
        let nb = filter_blocks(n_keys as u64, millibits_per_key);
        let mut out = vec![0u8; HEADER_LEN + BLOCK_LEN * nb as usize];
        out[..4].copy_from_slice(&[LAYOUT_V1, HASH_XXH3_TABLE, 0, 0]);
        out[4..8].copy_from_slice(&nb.to_le_bytes());
        FilterBuilder { out, nb, added: 0 }
    }

    /// Adds one key's `key_hash`.
    pub(crate) fn add(&mut self, h: u64) {
        let at = HEADER_LEN + BLOCK_LEN * block_of(h, self.nb);
        // `block_of < nb`, so the block is inside `out`.
        let block = &mut self.out[at..at + BLOCK_LEN];
        for (w, m) in block.as_chunks_mut::<4>().0.iter_mut().zip(masks(h)) {
            *w = (u32::from_le_bytes(*w) | m).to_le_bytes();
        }
        self.added += 1;
    }

    /// Hashes added so far.
    #[cfg(test)]
    pub(crate) fn added(&self) -> usize {
        self.added
    }

    /// The encoded filter.
    pub(crate) fn finish(self) -> Vec<u8> {
        self.out
    }
}

/// Hashes per chunk of [`HashChunks`]: 64 KiB.
pub(crate) const HASH_CHUNK: usize = 8192;

/// A table builder's filter hashes, in fixed chunks rather than one `Vec`
/// (slice 028): the buffer grows by one chunk at a time, so it holds at
/// most one chunk more than the hashes, never the doubling slack of a
/// `Vec` nor a reallocation's second copy.
#[derive(Debug, Default)]
pub(crate) struct HashChunks {
    chunks: Vec<Vec<u64>>,
    len: usize,
}

impl HashChunks {
    pub(crate) fn push(&mut self, h: u64) {
        match self.chunks.last_mut() {
            Some(c) if c.len() < HASH_CHUNK => c.push(h),
            _ => {
                let mut c = Vec::with_capacity(HASH_CHUNK);
                c.push(h);
                self.chunks.push(c);
            }
        }
        self.len += 1;
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Bytes of memory the chunks hold.
    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.chunks.len() * HASH_CHUNK * size_of::<u64>()
            + self.chunks.capacity() * size_of::<Vec<u64>>()
    }

    /// The encoded `GF1` filter over the hashes ([`build_filter`]'s bytes).
    pub(crate) fn build(&self, millibits_per_key: u32) -> Vec<u8> {
        build_filter_iter(
            self.len,
            self.chunks.iter().flatten().copied(),
            millibits_per_key,
        )
    }
}

/// A parsed, bounds-checked view of a `GF1` filter.
#[derive(Debug, Clone, Copy)]
pub struct FilterReader<'a> {
    data: &'a [u8],
    n_blocks: u32,
}

impl<'a> FilterReader<'a> {
    /// Checks the header (layout, hash id, reserved and padding bytes zero,
    /// `n_blocks >= 1`) and that `data` is exactly the header plus the blocks.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < HEADER_LEN {
            return Err(Error::corruption("GF1 filter: shorter than its header"));
        }
        if data[0] != LAYOUT_V1 {
            return Err(Error::corruption("GF1 filter: unknown layout"));
        }
        if data[1] != HASH_XXH3_TABLE {
            return Err(Error::corruption("GF1 filter: unknown hash"));
        }
        if get_u16(data, 2) != 0 || data[8..HEADER_LEN].iter().any(|&b| b != 0) {
            return Err(Error::corruption("GF1 filter: reserved bytes not zero"));
        }
        let n_blocks = get_u32(data, 4);
        if n_blocks == 0 {
            return Err(Error::corruption("GF1 filter: zero blocks"));
        }
        let want = HEADER_LEN as u64 + BLOCK_LEN as u64 * u64::from(n_blocks);
        if data.len() as u64 != want {
            return Err(Error::corruption(
                "GF1 filter: length does not match n_blocks",
            ));
        }
        Ok(FilterReader { data, n_blocks })
    }

    /// A reader over `data` that [`FilterReader::parse`] already accepted
    /// with this `n_blocks`.
    pub(crate) fn from_parsed(data: &'a [u8], n_blocks: u32) -> Self {
        FilterReader { data, n_blocks }
    }

    /// Number of 32-byte blocks.
    pub fn n_blocks(&self) -> u32 {
        self.n_blocks
    }

    /// False only if no key with this hash was added.
    pub fn may_contain(&self, hash: u64) -> bool {
        let at = HEADER_LEN + BLOCK_LEN * block_of(hash, self.n_blocks);
        // `parse` checked the length, and `block_of < n_blocks`.
        let block = &self.data[at..at + BLOCK_LEN];
        let mut hit = true;
        for (i, m) in masks(hash).into_iter().enumerate() {
            hit &= get_u32(block, 4 * i) & m != 0;
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slice 028: the one-pass builder, in any hash order, and the chunked
    /// hash list make `build_filter`'s bytes.
    #[test]
    fn filter_builder_and_hash_chunks_make_build_filters_bytes() {
        for n in [
            0usize,
            1,
            7,
            100,
            HASH_CHUNK - 1,
            HASH_CHUNK,
            3 * HASH_CHUNK + 5,
        ] {
            let hashes: Vec<u64> = (0..n as u64)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 7))
                .collect();
            let want = build_filter(&hashes, DEFAULT_MILLIBITS_PER_KEY);
            let mut f = FilterBuilder::new(n, DEFAULT_MILLIBITS_PER_KEY);
            hashes.iter().rev().for_each(|&h| f.add(h));
            assert_eq!(f.added(), n);
            assert_eq!(f.finish(), want, "{n} hashes, reversed");
            let mut c = HashChunks::default();
            hashes.iter().for_each(|&h| c.push(h));
            assert_eq!(c.len(), n);
            assert_eq!(
                c.build(DEFAULT_MILLIBITS_PER_KEY),
                want,
                "{n} hashes, chunked"
            );
            assert!(c.memory_bytes() >= n * 8, "{n} hashes");
            assert!(
                c.memory_bytes() <= n * 8 + HASH_CHUNK * 8 + 64 * 24,
                "{n} hashes"
            );
        }
    }
}
