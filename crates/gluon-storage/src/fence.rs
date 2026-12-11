//! In-memory SIMD fence index over a table's index block (slice 017).
//!
//! Built at `Table::open` from the verified index entries (each data
//! block's last internal key); no format change. It answers the two index
//! searches with exactly the results of `partition_point`:
//!
//! - [`FenceIndex::search_get`]: the number of entries `(k, s)` with
//!   `cmp_internal(k, s, key, snapshot) == Less`;
//! - [`FenceIndex::search_seek`]: the number of entries whose user key is
//!   `< key`.
//!
//! Design (slice 017, requirement 1, after P1's `FenceIndex`): the common
//! prefix of all index keys; fixed-width big-endian heads after it (8 bytes,
//! or two `i32` columns); a static 16-ary tree searched with `rank16_i32`
//! at each level; ties among equal heads settled by a full-key compare
//! with `mismatch`, then the seq.

use gluon_simd::Kernels;

use crate::key::Seq;

/// The index entries a fence index is built over and settles ties against.
///
/// Entry `i` is data block `i`'s last internal key `(key(i), seq(i))`.
/// Entries are strictly increasing in internal order (`cmp_internal`), as
/// `Table::open` verifies.
pub trait FenceKeys {
    /// Number of entries.
    fn count(&self) -> usize;
    /// User key of entry `i`, for `i < count()`.
    fn key(&self, i: usize) -> &[u8];
    /// Seq of entry `i`, for `i < count()`.
    fn seq(&self, i: usize) -> Seq;
}

/// A static 16-ary tree of key heads over a table's index entries.
///
/// Holds no copy of the keys: every search takes the [`FenceKeys`] it was
/// built from, to settle head ties.
#[derive(Debug, Default)]
pub struct FenceIndex {
    // Fields are the implementer's; this placeholder keeps the stub
    // compiling.
    _todo: (),
}

impl FenceIndex {
    /// Builds the index over `keys`.
    pub fn build<K: FenceKeys + ?Sized>(keys: &K) -> FenceIndex {
        let _ = keys;
        todo!("slice 017: FenceIndex::build")
    }

    /// Number of entries the index was built over.
    pub fn len(&self) -> usize {
        todo!("slice 017: FenceIndex::len")
    }

    /// Whether the index has no entries.
    pub fn is_empty(&self) -> bool {
        todo!("slice 017: FenceIndex::is_empty")
    }

    /// Bytes of memory the index holds (slice 017, requirement 3).
    pub fn memory_bytes(&self) -> usize {
        todo!("slice 017: FenceIndex::memory_bytes")
    }

    /// `partition_point` of `cmp_internal(key(i), seq(i), key, snapshot) ==
    /// Less` over `keys`, which must be the entries the index was built
    /// from. In `0..=len()`.
    pub fn search_get<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
    ) -> usize {
        let _ = (keys, key, snapshot, kernels);
        todo!("slice 017: FenceIndex::search_get")
    }

    /// `partition_point` of `key(i) < key` over `keys`, which must be the
    /// entries the index was built from. In `0..=len()`.
    pub fn search_seek<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        kernels: &Kernels,
    ) -> usize {
        let _ = (keys, key, kernels);
        todo!("slice 017: FenceIndex::search_seek")
    }
}
