//! Point lookups over a set of pages (design 03 §5.1 stages S4 and S8).

use super::{FenceIndex, Found, Kernels, Page, Seq};

/// The pages of one sorted run, held in memory, with their fence index.
#[derive(Debug)]
pub struct PageSet {
    pub(super) pages: Vec<Page>,
    pub(super) fences: FenceIndex,
}

impl PageSet {
    /// The pages, in order; `pages()[i]` has `page_no = i`.
    pub fn pages(&self) -> &[Page] {
        &self.pages
    }

    pub fn fences(&self) -> &FenceIndex {
        &self.fences
    }

    /// Step 1, the fence search: `self.fences().search(self.pages(), key, kernels)`.
    pub fn locate(&self, key: &[u8], kernels: &Kernels) -> usize {
        self.fences.search(&self.pages, key, kernels)
    }

    /// Step 2, the in-page search starting at page `page`
    /// (`page < self.pages().len()`): the newest version of `key` with
    /// `seq <= snapshot`, moving onto later pages where the key's versions
    /// continue (`CONT_NEXT`). The answer is correct when `page` is
    /// `locate(key)`; a later start page may miss versions (the A3 canary).
    pub fn get_at(
        &self,
        page: usize,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
    ) -> Option<Found<'_>> {
        let _ = (page, key, snapshot, kernels);
        todo!("P1: PageSet::get_at")
    }

    /// The newest version of `key` with `seq <= snapshot`:
    /// `get_at(locate(key), ...)`.
    pub fn get(&self, key: &[u8], snapshot: Seq, kernels: &Kernels) -> Option<Found<'_>> {
        let _ = (key, snapshot, kernels);
        todo!("P1: PageSet::get")
    }
}
