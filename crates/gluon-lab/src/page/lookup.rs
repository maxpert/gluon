//! Point lookups over a set of pages (design 03 §5.1 stages S4 and S8).

use gluon_storage::Result;
use gluon_storage::key::{key_hash, tag};

use super::layout::{PageView, Step};
use super::{FenceIndex, Found, Kernels, Page, Seq};

/// The pages of one sorted run, held in memory, with their fence index.
///
/// The pages are the builder's output, which is what a page that passed
/// verification at page-in looks like (design 03 §1.2): lookups parse each
/// page's header but do not re-verify the checksum.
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
    ///
    /// A page that fails a structural check yields `None`; builder pages
    /// never do (see [`PageSet::try_get_at`] for the error).
    pub fn get_at(
        &self,
        page: usize,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
    ) -> Option<Found<'_>> {
        let got = self.try_get_at(page, key, snapshot, kernels);
        debug_assert!(got.is_ok(), "builder page failed a check: {got:?}");
        got.ok().flatten()
    }

    /// As [`PageSet::get_at`], reporting a corrupt page as an error. A
    /// `page` past the end is a miss.
    pub fn try_get_at(
        &self,
        page: usize,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
    ) -> Result<Option<Found<'_>>> {
        let t = tag(key_hash(key));
        let mut p = page;
        let Some(first) = self.pages.get(p) else {
            return Ok(None);
        };
        let mut view = PageView::parse(&first.bytes)?;
        let mut step = view.search(key, t, snapshot, kernels)?;
        loop {
            match step {
                Step::Found(i) => return found(&view, i).map(Some),
                Step::Miss => return Ok(None),
                Step::Continue => {
                    p += 1;
                    let Some(next) = self.pages.get(p) else {
                        return Ok(None);
                    };
                    view = PageView::parse(&next.bytes)?;
                    step = view.search_continued(snapshot)?;
                }
            }
        }
    }

    /// The newest version of `key` with `seq <= snapshot`:
    /// `get_at(locate(key), ...)`.
    pub fn get(&self, key: &[u8], snapshot: Seq, kernels: &Kernels) -> Option<Found<'_>> {
        self.get_at(self.locate(key, kernels), key, snapshot, kernels)
    }

    /// As [`PageSet::get`], also counting the fence search's full-key
    /// comparisons (head ties) into `ties`. For diagnostics.
    pub fn get_counting_ties(
        &self,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
        ties: &mut u64,
    ) -> Option<Found<'_>> {
        let page = self.fences.search_by(&self.pages[..], key, kernels, ties);
        self.get_at(page, key, snapshot, kernels)
    }
}

/// Entry `i` of `view` as a lookup result.
#[inline]
pub(super) fn found<'a>(view: &PageView<'a>, i: usize) -> Result<Found<'a>> {
    Ok(Found {
        seq: view.seq(i)?,
        kind: view.kind(i)?,
        value: view.value(i)?,
    })
}
