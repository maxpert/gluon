//! `GB1` data blocks: design §6.3, as amended by m0-plan §P3.
//!
//! Slice 002 red commit: interface only. Bodies are `todo!()` until the
//! implementer's green commit.

use gluon_simd::Kernels;

use crate::error::Result;
use crate::key::{Kind, Seq};

/// Most entries in one block.
pub const BLOCK_MAX_ENTRIES: usize = 256;

/// Default target size of a block in bytes.
pub const DEFAULT_BLOCK_BYTES: usize = 8 << 10;

/// One decoded entry, owned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
}

/// Builds one `GB1` data block from entries added in internal order
/// (user key ascending, seq descending).
#[derive(Debug, Default)]
pub struct BlockBuilder {
    _todo: (),
}

impl BlockBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        todo!("slice 002")
    }

    /// Appends an entry. Entries must arrive in internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        let _ = (key, seq, kind, value);
        todo!("slice 002")
    }

    /// Entries added since the last `finish`.
    pub fn len(&self) -> usize {
        todo!("slice 002")
    }

    /// Whether no entry has been added since the last `finish`.
    pub fn is_empty(&self) -> bool {
        todo!("slice 002")
    }

    /// Estimated size in bytes of the block `finish` would return now.
    pub fn estimated_size(&self) -> usize {
        todo!("slice 002")
    }

    /// Encodes the block and leaves the builder empty, ready for the next
    /// block. Must not be called on an empty builder.
    pub fn finish(&mut self) -> Vec<u8> {
        todo!("slice 002")
    }
}

/// A parsed, bounds-checked view of one `GB1` data block.
#[derive(Debug, Clone, Copy)]
pub struct BlockReader<'a> {
    data: &'a [u8],
    kernels: &'static Kernels,
}

impl<'a> BlockReader<'a> {
    /// Parses `data` with the process-wide kernels (`gluon_simd::kernels()`).
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::parse_with_kernels(data, gluon_simd::kernels())
    }

    /// Parses `data`, using `kernels` for every seek and get. Tests use this
    /// to force a SIMD level; results must not depend on it.
    pub fn parse_with_kernels(data: &'a [u8], kernels: &'static Kernels) -> Result<Self> {
        let _ = (data, kernels);
        todo!("slice 002")
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        todo!("slice 002")
    }

    /// Always false for a parsed block (`n >= 1`).
    pub fn is_empty(&self) -> bool {
        todo!("slice 002")
    }

    /// Entry `i`, for `i < len()`.
    pub fn entry(&self, i: usize) -> Result<Entry> {
        let _ = i;
        todo!("slice 002")
    }

    /// Lower bound: index of the first entry whose user key is `>= key`, or
    /// `len()` if there is none.
    pub fn seek(&self, key: &[u8]) -> Result<usize> {
        let _ = key;
        todo!("slice 002")
    }

    /// The newest version of `key` in this block with `seq <= snapshot`.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        let _ = (key, snapshot);
        todo!("slice 002")
    }
}
