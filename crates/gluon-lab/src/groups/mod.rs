//! Spike P3 (slice 027): `GB2` key pages with page groups, design 04 §1.
//!
//! A **group** is one key page (a `GB2` page of kind 0 with the common
//! trailer) and the run pages that follow it: raw 4,096-byte pages that hold
//! the group's `RunValue` bytes back to back (§1.2). Values over 65,536 bytes
//! live in the **large region** after the group region (§1.5).
//!
//! The builder and reader follow design 04 §1.3 to §1.5 byte for byte, so
//! G1 can reuse them as an oracle. The code is correct, not durable: the
//! table lives in memory as a `Vec<Page>`, there is no footer page and no
//! index pages. [`TableMeta`] carries what the footer would (§1.6), and
//! [`GroupRef`] what index level 0 and the fence leaf would (§1.6, §2.2).
//!
//! Lab choices the spec leaves open (see the slice's report):
//!
//! - The object seed of the key-page trailer (design 03 §1.2) uses a zero
//!   `store_uuid` and `origin_shard` 0, with the `object_id` and `nonce` of
//!   [`TableMeta`].
//! - The key heap does not repeat the head bytes (design 01 §6.1).
//! - Unused lanes of the `kinds` line are 0.
//!
//! Spike P4 adds the timed read path: [`fast`] (SIMD get and scan over key
//! pages, P3's [`Reader`] as the oracle) and [`frames`] (the same over a
//! file through a small page cache).

mod builder;
pub mod fast;
pub mod frames;
mod layout;
mod model;
mod reader;

pub use builder::{GroupBuilder, TieMinFill};
pub use gluon_storage::key::{Kind, Seq};
pub use model::{CacheConfig, ColdReadModel, FrameClass, GetCost, ModelStats, PageCache};
pub use reader::{EntryInfo, Group, GroupEntry, Reader};

pub use crate::page::{PAGE_SIZE, PAYLOAD_END, Page};

use gluon_storage::{Error, Result};
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// Largest allowed inline cutoff `C` (`INLINE_LIMIT`, §1.1).
pub const INLINE_LIMIT: usize = 2048;
/// Longest `RunValue`, and the largest step of `rend` (§1.1, §1.8).
pub const RUN_VALUE_MAX: usize = 65_536;
/// Longest value of any class (§1.1).
pub const LARGE_VALUE_MAX: usize = 67_108_864;
/// Most run pages in one group (§1.2).
pub const MAX_RUN_PAGES: usize = 64;
/// Longest run of one group: `MAX_RUN_PAGES × 4,096` (§1.3).
pub const MAX_RUN_BYTES: usize = MAX_RUN_PAGES * PAGE_SIZE;
/// Bytes in one segment of a large value (§1.5, design 03 §1.4).
pub const SEGMENT_SIZE: usize = 65_536;
/// Directory entries in one large directory page (§1.5, design 03 §1.4).
pub const DIR_ENTRIES: usize = 509;

/// `SEED_FILE` of `gluon-storage`'s `coding.rs`: run-page hashes (§1.2),
/// large directories and references (§1.5), and object seeds.
pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");

/// `page_type` of a key page in the trailer (design 03 §1.2: 1 data).
pub const PAGE_TYPE_DATA: u8 = 1;
/// `page_type` of a large directory page (design 04 §0.1, design 03 §1.2).
pub const PAGE_TYPE_LARGE_DIR: u8 = 5;

/// The value class of an entry: bits 0-2 of its `kinds` byte (§1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueKind {
    /// Kind 0: the value is in the key page's value heap.
    Inline = 0,
    /// Kind 1: a deletion; no value.
    Tombstone = 1,
    /// Kind 3: the value is an extent in the large region; the value heap
    /// holds its 16-byte reference.
    Large = 3,
    /// Kind 4: the value is in the group's run.
    Run = 4,
}

/// The writer's cutoffs `(C, O)`: `inline_value_max` and
/// `old_version_inline_max` (§1.1), with `O ≤ C ≤ 2,048`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cutoffs {
    inline_max: u16,
    old_inline_max: u16,
}

impl Cutoffs {
    /// `InvalidArgument` when `inline_max > 2,048` or
    /// `old_inline_max > inline_max` (§1.1, "Range").
    pub fn new(inline_max: usize, old_inline_max: usize) -> Result<Cutoffs> {
        if inline_max > INLINE_LIMIT {
            return Err(Error::InvalidArgument(format!(
                "inline_value_max {inline_max} is above {INLINE_LIMIT}"
            )));
        }
        if old_inline_max > inline_max {
            return Err(Error::InvalidArgument(format!(
                "old_version_inline_max {old_inline_max} is above inline_value_max {inline_max}"
            )));
        }
        // Both are at most 2,048, so they fit a u16.
        Ok(Cutoffs {
            inline_max: inline_max as u16,
            old_inline_max: old_inline_max as u16,
        })
    }

    /// `C`.
    pub fn inline_max(&self) -> usize {
        usize::from(self.inline_max)
    }

    /// `O`.
    pub fn old_inline_max(&self) -> usize {
        usize::from(self.old_inline_max)
    }

    /// The class §1.1 gives a `Value` entry of `len` bytes; `same_key` is
    /// its `SAME_KEY` bit (it is an older version of its key in the table).
    /// `InvalidArgument` when `len > 67,108,864`.
    pub fn class(&self, len: usize, same_key: bool) -> Result<ValueKind> {
        if len > LARGE_VALUE_MAX {
            return Err(Error::InvalidArgument(format!(
                "a value of {len} bytes is above {LARGE_VALUE_MAX}"
            )));
        }
        Ok(self.class_of(len, same_key))
    }

    /// [`Cutoffs::class`] for `len ≤ LARGE_VALUE_MAX`; longer lengths are
    /// classed `Large` (the parser checks the upper bound separately).
    pub(crate) fn class_of(&self, len: usize, same_key: bool) -> ValueKind {
        let limit = if same_key {
            self.old_inline_max()
        } else {
            self.inline_max()
        };
        if len == 0 || (len <= RUN_VALUE_MAX && len <= limit) {
            ValueKind::Inline
        } else if len <= RUN_VALUE_MAX {
            ValueKind::Run
        } else {
            ValueKind::Large
        }
    }
}

/// What a table's footer would record for the reader (design 04 §1.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableMeta {
    pub object_id: u64,
    pub nonce: u64,
    /// The `(C, O)` the table was built with; the parser checks every kind
    /// against them (§1.8).
    pub cutoffs: Cutoffs,
    /// `G`, the number of groups.
    pub key_pages: u32,
    /// Key pages plus run pages. The large region starts here
    /// (`large_first = group_pages`).
    pub group_pages: u32,
    pub large_pages: u32,
}

/// What index level 0 and the fence leaf hold for one key page
/// (design 04 §1.6, §2.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRef {
    /// Logical page of the key page.
    pub page: u32,
    /// The key page's `run_pages`.
    pub run: u8,
    /// `ceil(vheap_off / 64)`: the key page's front region in 64-byte lines.
    pub front: u8,
    /// User key of the key page's last entry.
    pub last_key: Vec<u8>,
    /// Sequence number of the key page's last entry.
    pub last_seq: Seq,
}

/// A built table: the group region, then the large region.
#[derive(Debug)]
pub struct GroupTable {
    /// `pages[p]` is logical page `p`; `pages.len() = group_pages + large_pages`.
    pub pages: Vec<Page>,
    pub meta: TableMeta,
    /// One entry per key page, in key order.
    pub fence: Vec<GroupRef>,
}

/// The object seed of design 03 §1.2 with a zero `store_uuid` and
/// `origin_shard` 0: XXH3-64 of `[0; 16] ‖ 0u32 ‖ object_id ‖ nonce`
/// (little-endian) with `SEED_FILE`. Key pages and large directory pages
/// carry `XXH3-64(page[0x000..0xFF8], object_seed)` in their trailer.
pub fn object_seed(object_id: u64, nonce: u64) -> u64 {
    let mut b = [0u8; 36];
    // store_uuid (16 zero bytes) and origin_shard (u32 0) stay zero.
    b[20..28].copy_from_slice(&object_id.to_le_bytes());
    b[28..36].copy_from_slice(&nonce.to_le_bytes());
    xxh3_64_with_seed(&b, SEED_FILE)
}
