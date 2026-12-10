//! `GF1` split-block Bloom filter: design §6.5, as amended by m0-plan §P3.
//!
//! Slice 002 red commit: interface only. Bodies are `todo!()` until the
//! implementer's green commit.

use crate::error::Result;

/// Default filter density: 10 bits per key.
pub const DEFAULT_MILLIBITS_PER_KEY: u32 = 10_000;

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

/// `n_blocks = max(1, ceil(n_keys * millibits_per_key / 256_000))`.
pub fn filter_blocks(n_keys: u64, millibits_per_key: u32) -> u32 {
    let _ = (n_keys, millibits_per_key);
    todo!("slice 002")
}

/// Encodes a `GF1` filter over `hashes`, one `key_hash` per distinct user
/// key; `n_keys` is `hashes.len()`.
pub fn build_filter(hashes: &[u64], millibits_per_key: u32) -> Vec<u8> {
    let _ = (hashes, millibits_per_key);
    todo!("slice 002")
}

/// A parsed, bounds-checked view of a `GF1` filter.
#[derive(Debug, Clone, Copy)]
pub struct FilterReader<'a> {
    data: &'a [u8],
}

impl<'a> FilterReader<'a> {
    /// Checks the header and that the blocks fit in `data`.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let _ = data;
        todo!("slice 002")
    }

    /// Number of 32-byte blocks.
    pub fn n_blocks(&self) -> u32 {
        todo!("slice 002")
    }

    /// False only if no key with this hash was added.
    pub fn may_contain(&self, hash: u64) -> bool {
        let _ = hash;
        todo!("slice 002")
    }
}
