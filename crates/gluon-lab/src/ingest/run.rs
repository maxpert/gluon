//! Frozen runs (design 03 §2.3): sorted `GB2` data pages held in memory.

use gluon_storage::key::Kind;

use super::buffer::Rec;
use super::page::{self, PageView};
use super::{Lookup, PAGE_SIZE};

/// A sealed buffer's records as `GB2` data pages (design 03 §1.2, §1.3),
/// in `(key ascending, seq descending)` order.
///
/// Besides the pages it keeps one fence per page, the page's last key, for
/// point reads. Design 03's run also carries a filter and a window column;
/// P2 does not need them.
#[derive(Debug)]
pub struct FrozenRun {
    object_id: u64,
    bytes: Vec<u8>,
    pages: usize,
    entries: usize,
    fence_keys: Vec<u8>,
    fence_ends: Vec<u32>,
}

/// One entry of a frozen run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunEntry {
    /// The user key.
    pub key: Vec<u8>,
    /// The entry's sequence number.
    pub seq: u64,
    /// Value or tombstone.
    pub kind: Kind,
    /// The value; empty for a tombstone.
    pub value: Vec<u8>,
}

impl FrozenRun {
    /// Builds the run of `n` entries, `entry(i)` in run order.
    pub(super) fn build<'a>(
        object_id: u64,
        n: usize,
        entry: impl Fn(usize) -> Rec<'a>,
    ) -> FrozenRun {
        let b = page::build(object_id, n, entry);
        FrozenRun {
            object_id,
            bytes: b.bytes,
            pages: b.pages,
            entries: b.entries,
            fence_keys: b.fence_keys,
            fence_ends: b.fence_ends,
        }
    }

    /// A run from pages read back from a file: `bytes` must be whole
    /// pages of object `object_id`, numbered from 0, each passing
    /// `page::validate`. Corrupt bytes are an error, never a panic.
    pub(super) fn from_pages(object_id: u64, bytes: Vec<u8>) -> Result<FrozenRun, String> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(PAGE_SIZE) {
            return Err(format!(
                "run {object_id}: {} bytes is not whole pages",
                bytes.len()
            ));
        }
        let pages = bytes.len() / PAGE_SIZE;
        let mut fence_keys = Vec::new();
        let mut fence_ends = Vec::with_capacity(pages);
        let mut entries = 0;
        for (i, p) in bytes.as_chunks::<PAGE_SIZE>().0.iter().enumerate() {
            let page_no = u32::try_from(i).map_err(|_| "too many pages".to_string())?;
            let last = page::validate(p, object_id, page_no)
                .map_err(|e| format!("run {object_id} page {i}: {e}"))?;
            entries += PageView::new(p).len();
            fence_keys.extend_from_slice(&last);
            fence_ends.push(fence_keys.len() as u32);
        }
        Ok(FrozenRun {
            object_id,
            bytes,
            pages,
            entries,
            fence_keys,
            fence_ends,
        })
    }

    /// The object id given at seal; every page's trailer carries it.
    pub fn object_id(&self) -> u64 {
        self.object_id
    }

    /// Every page, concatenated: a multiple of [`super::PAGE_SIZE`] bytes.
    /// These are the exact bytes [`super::flush`] writes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Pages in the run.
    pub fn page_count(&self) -> usize {
        self.pages
    }

    /// Entries in the run: the sum of the pages' entry counts.
    pub fn len(&self) -> usize {
        self.entries
    }

    /// Whether the run has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    fn page(&self, p: usize) -> PageView<'_> {
        PageView::new(&self.bytes[p * PAGE_SIZE..(p + 1) * PAGE_SIZE])
    }

    fn fence(&self, p: usize) -> &[u8] {
        let start = if p == 0 {
            0
        } else {
            self.fence_ends[p - 1] as usize
        };
        &self.fence_keys[start..self.fence_ends[p] as usize]
    }

    /// The newest version of `key` in this run.
    ///
    /// Binary search over the page fences, then over the page's entries.
    /// Scalar: P1 measures the SIMD in-page search.
    pub fn get(&self, key: &[u8]) -> Option<Lookup<'_>> {
        // The first page whose last key is >= key holds key's newest
        // version, if the run has the key at all.
        let (mut lo, mut hi) = (0, self.pages);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.fence(mid) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == self.pages {
            return None;
        }
        let page = self.page(lo);
        let n = page.len();
        let mut lo = 0;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if page.cmp_key(mid, key).is_lt() {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < n && page.cmp_key(lo, key).is_eq() {
            Some(match page.kind(lo) {
                Kind::Value => Lookup::Value(page.value(lo)),
                Kind::Tombstone => Lookup::Deleted,
            })
        } else {
            None
        }
    }

    /// Every entry, in page order.
    pub fn iter(&self) -> RunIter<'_> {
        RunIter {
            run: self,
            page: 0,
            entry: 0,
        }
    }
}

/// Iterator of [`FrozenRun::iter`].
#[derive(Debug)]
pub struct RunIter<'a> {
    run: &'a FrozenRun,
    page: usize,
    entry: usize,
}

impl Iterator for RunIter<'_> {
    type Item = RunEntry;

    fn next(&mut self) -> Option<RunEntry> {
        while self.page < self.run.pages {
            let page = self.run.page(self.page);
            if self.entry < page.len() {
                let i = self.entry;
                self.entry += 1;
                return Some(RunEntry {
                    key: page.key(i),
                    seq: page.seq(i),
                    kind: page.kind(i),
                    value: page.value(i).to_vec(),
                });
            }
            self.page += 1;
            self.entry = 0;
        }
        None
    }
}
