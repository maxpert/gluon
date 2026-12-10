//! Fence index: the first key's head of each page, searched with SIMD
//! (design 03 §5.1 stage S4).

use super::{Kernels, Page};

/// One fence per page: the head of the page's first key. Ties on the head
/// are settled against the full first key, read from the page.
#[derive(Debug, Default)]
pub struct FenceIndex {}

impl FenceIndex {
    /// Builds the fences for `pages`.
    pub fn build(pages: &[Page]) -> FenceIndex {
        let _ = pages;
        todo!("P1: FenceIndex::build")
    }

    /// Number of fences (one per page).
    pub fn len(&self) -> usize {
        todo!("P1: FenceIndex::len")
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes of memory the index uses, for the "bytes of index per key"
    /// report.
    pub fn index_bytes(&self) -> usize {
        todo!("P1: FenceIndex::index_bytes")
    }

    /// The page where a lookup of `key` starts, in `0..pages.len()` for a
    /// non-empty set. `pages` must be the pages the index was built from.
    pub fn search(&self, pages: &[Page], key: &[u8], kernels: &Kernels) -> usize {
        let _ = (pages, key, kernels);
        todo!("P1: FenceIndex::search")
    }
}
