//! The group reader: parse rules of design 04 §1.8 for key pages, run
//! pages and large references, over pages held in memory.

use gluon_storage::Result;

use super::{GroupRef, Page, Seq, TableMeta, ValueKind};

/// One entry as read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    /// The value's bytes, whatever its class; empty for a tombstone.
    pub value: Vec<u8>,
}

/// One group, read and verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    /// Logical page of the key page.
    pub page: u32,
    /// The key page's `run_pages`.
    pub run_pages: u32,
    /// The key page's entries, values resolved (run values from the run
    /// pages, large values from the large region).
    pub entries: Vec<GroupEntry>,
}

/// A reader over one table's pages.
///
/// Every page or meta that breaks a rule of design 04 §1.8 (or the design 03
/// §1.6 rules it extends) yields `Error::Corruption`, never a panic, and no
/// allocation or read is sized from an unchecked field.
#[derive(Debug)]
pub struct Reader<'a> {
    pages: &'a [Page],
    meta: TableMeta,
}

impl<'a> Reader<'a> {
    /// Checks `meta` (the footer rules of §1.8 that it carries) and that
    /// `pages.len() = group_pages + large_pages`, then walks the key pages
    /// from logical page 0 (next key page `p + 1 + run_pages`), verifying
    /// each key page's trailer and structure, so that the class of every
    /// page of the group region is known: key page or run page. The walk
    /// must visit exactly `key_pages` key pages and end at `group_pages`.
    pub fn open(pages: &'a [Page], meta: TableMeta) -> Result<Reader<'a>> {
        let _ = (pages, meta);
        todo!("slice 027: Reader::open")
    }

    /// Logical pages of the key pages, in order.
    pub fn key_page_numbers(&self) -> Vec<u32> {
        let _ = (self.pages, self.meta);
        todo!("slice 027: Reader::key_page_numbers")
    }

    /// The group whose key page is logical page `p`. The key page is
    /// verified (trailer, §1.8 rules under the table's `(C, O)`); each run
    /// page is checked against `rhash` and the last one's zero padding; large
    /// values are read and verified. `Corruption` when `p` is not a key page
    /// (a run page is never parsed).
    pub fn group(&self, p: u32) -> Result<Group> {
        let _ = p;
        todo!("slice 027: Reader::group")
    }

    /// As [`Reader::group`] for `r.page`, coming through an index or fence
    /// entry: also `Corruption` when the header's `run_pages` differs from
    /// `r.run` or `ceil(vheap_off / 64)` differs from `r.front` (§1.8,
    /// "Group position").
    pub fn group_at(&self, r: &GroupRef) -> Result<Group> {
        let _ = r;
        todo!("slice 027: Reader::group_at")
    }

    /// Every entry of the table in internal order, every value resolved and
    /// verified. Also checks `CONT_PREV` clear on key page 0 and `CONT_NEXT`
    /// clear on the last key page.
    pub fn scan(&self) -> Result<Vec<GroupEntry>> {
        todo!("slice 027: Reader::scan")
    }

    /// The newest version of `key` with `seq ≤ snapshot`, tombstones
    /// included, found through `fence` (one [`GroupRef`] per key page) and
    /// following `CONT_NEXT` to the key page at `p + 1 + run_pages`.
    pub fn get(&self, fence: &[GroupRef], key: &[u8], snapshot: Seq) -> Result<Option<GroupEntry>> {
        let _ = (fence, key, snapshot);
        todo!("slice 027: Reader::get")
    }
}
