//! Spike P1: 4 KiB pages with SIMD in-page search (`the design notes`).
//!
//! Pages follow the `GB2` data-page layout of design 03 §1.3 with the common
//! trailer of §1.2. A lookup (§5.1, stages S4 and S8) is two steps:
//!
//! 1. [`PageSet::locate`]: the fence search over the first key of every page
//!    ([`FenceIndex`]), which picks the page where the lookup starts;
//! 2. [`PageSet::get_at`]: the in-page search from that page (SIMD rank over
//!    hints and heads, tags, key verification, the visibility check), which
//!    moves onto later pages where the key's versions continue.
//!
//! [`PageSet::get`] composes the two. Every search takes an explicit
//! [`Kernels`] table, so a caller can force the scalar path with
//! `Kernels::for_level(SimdLevel::Scalar)`; `gluon_simd::kernels()` honours
//! `GLUON_SIMD`.
//!
//! The spike is correct but not durable: no overflow values (values of
//! 2 KiB and up are out of scope), no filters, no checksum verification on
//! read.

mod builder;
mod fence;
mod file;
pub(crate) mod layout;
mod lookup;

pub use builder::PageBuilder;
pub use fence::{FenceIndex, Separators};
pub use file::FilePages;
pub use gluon_simd::{Kernels, SimdLevel};
pub use gluon_storage::key::{Kind, Seq};
pub use lookup::PageSet;

/// Bytes in a page (and in a frame).
pub const PAGE_SIZE: usize = 4096;

/// End of the payload: the 24-byte trailer starts here (design 03 §1.2).
pub const PAYLOAD_END: usize = 0xFE8;

/// Most entries in one page (design 03 §1.3).
pub const MAX_ENTRIES: usize = 256;

/// Longest key, in bytes (design 03 §1.3, binding).
pub const MAX_KEY_LEN: usize = 1024;

/// Longest inline value, in bytes (design 03 §1.3). Longer values would be
/// overflow values, which the spike does not build.
pub const MAX_VALUE_LEN: usize = 2048;

/// One 4 KiB page, aligned like a frame.
#[derive(Clone)]
#[repr(C, align(4096))]
pub struct Page {
    bytes: [u8; PAGE_SIZE],
}

impl Page {
    /// An all-zero page (a frame to read into).
    pub fn zeroed() -> Page {
        Page {
            bytes: [0; PAGE_SIZE],
        }
    }

    /// An all-zero page on the heap.
    pub fn boxed() -> Box<Page> {
        Box::new(Page::zeroed())
    }

    /// The page's bytes, exactly as they would be written to a file.
    pub fn bytes(&self) -> &[u8; PAGE_SIZE] {
        &self.bytes
    }

    /// The page's bytes, to read a page into.
    pub fn bytes_mut(&mut self) -> &mut [u8; PAGE_SIZE] {
        &mut self.bytes
    }
}

impl std::fmt::Debug for Page {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Page")
            .field(
                "page_no",
                &u32::from_le_bytes([
                    self.bytes[0xFF0],
                    self.bytes[0xFF1],
                    self.bytes[0xFF2],
                    self.bytes[0xFF3],
                ]),
            )
            .finish_non_exhaustive()
    }
}

/// The newest visible version of a key: what a point lookup returns.
///
/// A tombstone is returned as a hit with `kind == Kind::Tombstone` and an
/// empty value, as M0's `Table::get` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found<'a> {
    pub seq: Seq,
    pub kind: Kind,
    /// Borrowed from the page's value heap.
    pub value: &'a [u8],
}
