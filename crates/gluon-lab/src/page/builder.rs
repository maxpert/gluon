//! Page builder: sorted entries into `GB2` data pages (design 03 §1.3).

use gluon_storage::Result;

use super::{Kind, PageSet, Seq};

/// Packs entries, added in internal order (user key ascending, then seq
/// descending), into 4 KiB `GB2` data pages, and builds the fence index.
///
/// Builder rules from design 03 §1.3: a page closes when the next entry
/// does not fit in the 4,072-byte payload or `n` would pass 256, or by the
/// tie rule. Page `i` gets `page_no = i`.
#[derive(Debug, Default)]
pub struct PageBuilder {}

impl PageBuilder {
    pub fn new() -> Self {
        PageBuilder::default()
    }

    /// Appends one entry. Keys are at most 1,024 bytes; values are inline
    /// and below 2 KiB.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        let _ = (key, seq, kind, value);
        todo!("P1: PageBuilder::add")
    }

    /// Closes the last page and returns the pages with their fence index.
    pub fn finish(self) -> Result<PageSet> {
        todo!("P1: PageBuilder::finish")
    }
}
