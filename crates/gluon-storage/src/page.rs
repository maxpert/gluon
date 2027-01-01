//! `GB2` pages: the index pages of a table.
//!
//! - `IndexPageBuilder` packs the entries of one index level, added in internal
//!   order, into pages. Every byte is fixed by the entry stream and the
//!   [`ObjectIdentity`].
//! - `IndexPageView` applies every rule of a page (FORMAT.md, "Index pages")
//!   and reads it where it lies.
//! - `index` has the rules that only the index's meaning gives.
//!
//! Every rule failure is `Error::Corruption`, never a panic, and no
//! allocation or read is sized from an unchecked field.
//!
//! The reader and the builder share one derivation of the section offsets
//! (`layout::Sections`), so a page has exactly one valid layout.

mod builder;
pub mod index;
pub(crate) mod layout;
#[cfg(test)]
mod ref_tests;
mod view;

pub(crate) use layout::{is_newer, newer_error};

// These are defined outside the page layout.
#[cfg(gluon_canary)]
pub use crate::planted::canary;
#[cfg(not(gluon_canary))]
pub(crate) use crate::planted::canary;
pub(crate) use crate::planted::planted;
pub use crate::table_base::pages::{
    CODEC_MASK_SIMDLZ, MAX_DICTS, ObjectIdentity, PAGE_SIZE, PAYLOAD_END, PageBuf,
};
pub(crate) use crate::table_base::pages::{CODEC_SIMDLZ, count_check, unknown_codec};

pub(crate) use builder::IndexPageBuilder;
pub(crate) use canary::Canary;
pub(crate) use view::{IndexPageView, ViewMeta};

use crate::error::Error;
use crate::key::Seq;

/// Most entries in one page.
pub const MAX_ENTRIES: usize = 256;
/// Longest value of an index entry.
pub(crate) const INDEX_VALUE_MAX: usize = 5;
/// How full a page must be for the tie rule, in percent.
const TIE_MIN_FILL: usize = 75;

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

/// What the level above holds for one index page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexPageRef {
    /// Its logical page.
    pub(crate) page: u32,
    /// User key of its last entry.
    pub(crate) last_key: Vec<u8>,
    /// Sequence number of its last entry.
    pub(crate) last_seq: Seq,
}

/// One entry of a page.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PageEntry {
    pub(crate) key: Vec<u8>,
    pub(crate) seq: Seq,
}
