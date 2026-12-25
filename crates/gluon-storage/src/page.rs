//! `GB2` key pages with page groups.
//!
//! A **group** is one key page (a `GB2` page of kind 0 with the common
//! trailer) and the run pages after it. Values over 65,536 bytes are extents
//! in the **large region** after the group region.
//!
//! - [`GroupBuilder`] packs entries, added in internal order, into groups
//!   and a large region under the five writer numbers ([`BuilderConfig`]).
//!   Every byte is fixed by the entry stream, the config and the
//!   [`ObjectIdentity`].
//! - [`parse_key_page`] applies every page-level rule of FORMAT.md §5.4 and
//!   §5.5 to one key page.
//! - [`KeyPage::verify_run_page`] checks one run page against `rhash` and,
//!   for the last run page, its zero padding. A run page is never parsed.
//! - [`read_large`] reads and verifies one large extent.
//! - [`KeyPage::check_first`], [`KeyPage::check_last`],
//!   [`KeyPage::check_after`] and [`KeyPage::check_ref`] are the rules
//!   between key pages and between a key page and the index entry or fence
//!   entry that named it.
//!
//! Every rule failure is `Error::Corruption`, never a panic, and no
//! allocation or read is sized from an unchecked field.
//!
//! The builder keeps the open page's keys in one buffer and its entries as
//! fixed-size records, so a page costs no allocation per entry once the
//! buffers have grown.
//!
//! The parser and builder share one derivation of the section offsets
//! (`layout::Sections`), so a page has exactly one valid layout.

mod builder;
pub mod index;
mod large;
mod layout;
mod parse;
mod view;

pub(crate) use layout::{is_newer, newer_error, unknown_codec};

pub use builder::GroupBuilder;
pub(crate) use canary::Canary;
pub(crate) use large::{BuildError, LargeInput, LargeSource, MemLarge};
pub use parse::{KeyPage, parse_key_page, read_large};
pub(crate) use parse::{LargePages, check_large};
#[doc(hidden)]
pub use view::testing;
pub(crate) use view::{
    FullMeta, KeyCollect, KeyRef, ViewMeta, checks, count_check, take_page_rule,
};
pub use view::{IlvRange, KeyPageView, validate_key_page};

use crate::coding::{SEED_FILE, xxh3};
use crate::error::{Error, Result};
use crate::key::{MAX_VALUE_LEN, Seq};

/// Bytes in a page.
pub const PAGE_SIZE: usize = 4096;
/// End of a key page's payload: the trailer starts here.
pub const PAYLOAD_END: usize = 0xFE8;
/// Largest allowed `C` (`INLINE_LIMIT`).
pub const INLINE_LIMIT: usize = 2048;
/// Longest `RunValue`, and the largest step of `rend`.
pub const RUN_VALUE_MAX: usize = 65_536;
/// Longest value of any class.
pub const LARGE_VALUE_MAX: usize = 67_108_864;
/// Most run pages in one group.
pub const MAX_RUN_PAGES: usize = 64;
/// Longest run of one group: `MAX_RUN_PAGES × PAGE_SIZE`.
pub const MAX_RUN_BYTES: usize = MAX_RUN_PAGES * PAGE_SIZE;
/// Most entries in one key page.
pub const MAX_ENTRIES: usize = 256;
/// Bytes in one segment of a large value.
pub const SEGMENT_SIZE: usize = 65_536;
/// Directory entries in one large directory page.
pub const DIR_ENTRIES: usize = 509;
/// Largest allowed `S` (`small_value_max`).
pub const SMALL_VALUE_LIMIT: usize = 4096;
/// `page_type` of a key page in the trailer.
pub const PAGE_TYPE_DATA: u8 = 1;
/// `page_type` of a large directory page.
pub const PAGE_TYPE_LARGE_DIR: u8 = 5;

const _: () = assert!(LARGE_VALUE_MAX == MAX_VALUE_LEN);

/// One page's bytes.
pub type PageBuf = [u8; PAGE_SIZE];

/// The value class of an entry: bits 0-2 of its `kinds` byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueKind {
    /// Kind 0: the value is in the key page's value heap.
    Inline = 0,
    /// Kind 1: a deletion; no value.
    Tombstone = 1,
    /// Kind 2, `PackedValue`: the entry's bytes in the value heap are a packed
    /// value (`varint raw_len`, then one simdlz block), encoded with the
    /// page's dictionary (`dict`).
    PackedValue = 2,
    /// Kind 3: an extent in the large region; the value heap holds its
    /// 16-byte reference.
    Large = 3,
    /// Kind 4: the value is in the group's run.
    Run = 4,
    /// Kind 5, `PackedRun`: the entry's bytes out of the key page (the group's
    /// run, or the value stream of an ILV table, at `rend[i-1]..rend[i]`) are
    /// a packed value.
    PackedRun = 5,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

/// A table's `(C, O)`: `inline_value_max` and `old_version_inline_max`, with
/// `O ≤ C ≤ 2,048`. The parser checks every kind against them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cutoffs {
    inline_max: u16,
    old_inline_max: u16,
}

impl Cutoffs {
    /// `InvalidArgument` when `inline_max > 2,048` or
    /// `old_inline_max > inline_max`.
    pub fn new(inline_max: usize, old_inline_max: usize) -> Result<Cutoffs> {
        if inline_max > INLINE_LIMIT {
            return Err(invalid(format!(
                "inline_value_max {inline_max} is above {INLINE_LIMIT}"
            )));
        }
        if old_inline_max > inline_max {
            return Err(invalid(format!(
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

    /// The class of a `Value` entry of `len` bytes; `same_key` is its
    /// `SAME_KEY` bit. `InvalidArgument` when `len > 67,108,864`.
    pub fn class(&self, len: usize, same_key: bool) -> Result<ValueKind> {
        if len > LARGE_VALUE_MAX {
            return Err(invalid(format!(
                "a value of {len} bytes is above {LARGE_VALUE_MAX}"
            )));
        }
        Ok(self.class_of(len, same_key))
    }

    /// The inline limit of an entry: `O` for an older version, else `C`.
    fn limit(&self, same_key: bool) -> usize {
        if same_key {
            self.old_inline_max()
        } else {
            self.inline_max()
        }
    }

    /// [`Cutoffs::class`] without the upper bound (longer is `Large`).
    fn class_of(&self, len: usize, same_key: bool) -> ValueKind {
        if len == 0 || (len <= RUN_VALUE_MAX && len <= self.limit(same_key)) {
            ValueKind::Inline
        } else if len <= RUN_VALUE_MAX {
            ValueKind::Run
        } else {
            ValueKind::Large
        }
    }
}

/// The five writer numbers. `C` and `O` are recorded in the footer;
/// `tie_min_fill`, `S` and `R` only decide where a key page closes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BuilderConfig {
    /// `C`, `0..=2,048`.
    pub inline_max: usize,
    /// `O`, `0..=C`.
    pub old_inline_max: usize,
    /// `tie_min_fill` in percent, `0..=100`. 0 is the plain tie rule.
    pub tie_min_fill: u8,
    /// `S` = `small_value_max`, `0..=4,096`. 0 turns rule 5 off.
    pub small_value_max: usize,
    /// `R`, the small-value run cap in pages, `1..=64`.
    pub run_cap_pages: usize,
    /// Lean pages. When set, a key page whose value heap is empty (`vheap_len`
    /// = 0) omits its `vend` column and sets header flag bit 8, `NO_VEND`.
    /// When clear, every page has its `vend` column. Default `false`. Index
    /// pages never take it.
    pub lean_pages: bool,
    /// Where values above `inline_max` go: the key page's run
    /// ([`ValueLayout::Runs`], the default) or the table's value stream
    /// ([`ValueLayout::Interleaved`]).
    pub value_layout: ValueLayout,
}

/// The value layout of the tables a store writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ValueLayout {
    /// Values above `inline_value_max` go to their group's own run of pages.
    #[default]
    Runs,
    /// Values above `inline_value_max` go to the table's value stream, packed
    /// without gaps across key pages.
    Interleaved {
        /// How many pages before its key page a value may start:
        /// `1..=ILV_BACK_MAX` (16).
        max_back: u8,
    },
}

/// The format bound on `max_back`.
pub const ILV_BACK_MAX: u8 = 16;

/// The hold-back bound: the ILV page buffer's capacity less `max_back`: 15
/// closed pages waiting for a drain, the key page that created the partial
/// page and its 64-page range, and one `add` that closes a key page, opens one
/// and appends a 65,536-byte value (17).
pub const ILV_HOLD_PAGES: usize = 97;

impl BuilderConfig {
    /// `C` by default: 512.
    pub const DEFAULT_INLINE_MAX: usize = 512;
    /// `O` by default: 0.
    pub const DEFAULT_OLD_INLINE_MAX: usize = 0;
    /// `tie_min_fill` by default: 75%.
    pub const DEFAULT_TIE_MIN_FILL: u8 = 75;
    /// `S` by default: 128 bytes.
    pub const DEFAULT_SMALL_VALUE_MAX: usize = 128;
    /// `R` without calibration: `min(g + 1, 64)` with `g` = 1.
    pub const DEFAULT_RUN_CAP_PAGES: usize = 2;

    /// `InvalidArgument` when any number is outside its range.
    pub fn validate(&self) -> Result<()> {
        self.cutoffs()?;
        if self.tie_min_fill > 100 {
            return Err(invalid(format!(
                "tie_min_fill {} is above 100",
                self.tie_min_fill
            )));
        }
        if self.small_value_max > SMALL_VALUE_LIMIT {
            return Err(invalid(format!(
                "small_value_max {} is above {SMALL_VALUE_LIMIT}",
                self.small_value_max
            )));
        }
        if !(1..=MAX_RUN_PAGES).contains(&self.run_cap_pages) {
            return Err(invalid(format!(
                "run cap {} is outside 1..={MAX_RUN_PAGES} pages",
                self.run_cap_pages
            )));
        }
        if let ValueLayout::Interleaved { max_back } = self.value_layout
            && !(1..=ILV_BACK_MAX).contains(&max_back)
        {
            return Err(invalid(format!(
                "value_layout: max_back {max_back} is outside 1..={ILV_BACK_MAX}"
            )));
        }
        Ok(())
    }

    /// The ILV builder's page buffer, in pages: exactly `97 + max_back`;
    /// `None` under [`ValueLayout::Runs`].
    pub fn ilv_buffer_pages(&self) -> Option<usize> {
        match self.value_layout {
            ValueLayout::Runs => None,
            ValueLayout::Interleaved { max_back } => Some(ILV_HOLD_PAGES + usize::from(max_back)),
        }
    }

    /// `(C, O)`; `InvalidArgument` as [`Cutoffs::new`].
    pub fn cutoffs(&self) -> Result<Cutoffs> {
        Cutoffs::new(self.inline_max, self.old_inline_max)
    }
}

impl Default for BuilderConfig {
    fn default() -> Self {
        BuilderConfig {
            inline_max: Self::DEFAULT_INLINE_MAX,
            old_inline_max: Self::DEFAULT_OLD_INLINE_MAX,
            tie_min_fill: Self::DEFAULT_TIE_MIN_FILL,
            small_value_max: Self::DEFAULT_SMALL_VALUE_MAX,
            run_cap_pages: Self::DEFAULT_RUN_CAP_PAGES,
            lean_pages: false,
            value_layout: ValueLayout::Runs,
        }
    }
}

/// What binds a page to one incarnation of one object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectIdentity {
    pub store_uuid: [u8; 16],
    pub origin_shard: u32,
    pub object_id: u64,
    pub nonce: u64,
}

impl ObjectIdentity {
    /// `object_seed` = XXH3-64(`store_uuid` ‖ `origin_shard` ‖ `object_id`
    /// ‖ `nonce`, little-endian, seed = `SEED_FILE`).
    pub fn seed(&self) -> u64 {
        let mut b = [0u8; 36];
        b[0..16].copy_from_slice(&self.store_uuid);
        b[16..20].copy_from_slice(&self.origin_shard.to_le_bytes());
        b[20..28].copy_from_slice(&self.object_id.to_le_bytes());
        b[28..36].copy_from_slice(&self.nonce.to_le_bytes());
        xxh3(&b, SEED_FILE)
    }
}

/// What index level 0 and the fence leaf hold for one key page. The builder
/// returns one per key page; the parser checks a key page against the one that
/// named it ([`KeyPage::check_ref`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRef {
    /// Logical page of the key page.
    pub page: u32,
    /// The key page's `run_pages`.
    pub run: u8,
    /// `ceil(vheap_off / 64)`.
    pub front: u8,
    /// User key of the key page's last entry.
    pub last_key: Vec<u8>,
    /// Sequence number of the key page's last entry.
    pub last_seq: Seq,
}

/// A finished group region and large region, in memory.
#[derive(Debug, Clone)]
pub struct GroupRegion {
    /// `pages[p]` is logical page `p`: the group region (key pages and run
    /// pages), then the large region. `pages.len() = group_pages +
    /// large_pages`.
    pub pages: Vec<PageBuf>,
    /// `G`, the number of key pages.
    pub key_pages: u32,
    /// Key pages plus run pages; the large region starts here.
    pub group_pages: u32,
    pub large_pages: u32,
    /// One per key page, in key order.
    pub refs: Vec<GroupRef>,
}

/// What the parser needs from the table around a key page. The table reader
/// fills it from the footer; a frozen run fills it from its builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableContext {
    pub object_id: u64,
    /// The object seed ([`ObjectIdentity::seed`]).
    pub seed: u64,
    /// `(C, O)` the table was built with.
    pub cutoffs: Cutoffs,
    /// The key page's run must end below this ("Group position").
    pub group_pages: u32,
    /// Every large extent must lie inside this ("Large reference").
    pub large_pages: u32,
    /// Rule I1: the table's footer has `ILV_TABLE`. A key page has `FLAG_ILV`
    /// (header flag bit 7) exactly when this is set; the parsers check it
    /// against this, never against a process setting.
    pub ilv: bool,
    /// The footer's codec fields (F1, F4).
    pub codec: CodecContext,
}

/// The footer's codec fields a key page's trailer `codec`, trailer `dict` and
/// header `aux` are checked against at page-in. [`CodecContext::NONE`] for a
/// table written with codec 0 everywhere (`codec_mask` 0, no dictionary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CodecContext {
    /// The footer's `codec_mask` (`0xF1`): bit 4 set exactly when some key
    /// page has trailer codec 4. F1: a key page with codec 4 needs bit 4.
    pub codec_mask: u8,
    /// The footer's `dict_count` (`0xF0`), `0..=8`. F4: a key page's
    /// `dict` is at most this.
    pub dict_count: u8,
    /// `dict_ids[s - 1]` is the `dict_id` of the footer's directory entry
    /// for slot `s` (`1..=dict_count`); 0 past `dict_count`. F4: a key page
    /// with `dict = s ≥ 1` has `aux` = the low 32 bits of `dict_ids[s - 1]`.
    pub dict_ids: [u64; 8],
}

impl CodecContext {
    /// A codec-0 table: no codec, no dictionary.
    pub const NONE: CodecContext = CodecContext {
        codec_mask: 0,
        dict_count: 0,
        dict_ids: [0; 8],
    };

    /// F1 and F4 on a key page's trailer `codec`, trailer `dict` and header
    /// `aux`, against the footer's fields: `codec` is 0 or 4 (every other
    /// one is rejected); codec 4 needs bit 4 of `codec_mask`; codec 0 has `dict`
    /// 0 and `aux` 0; `dict` is at most `dict_count` (and 8); with `dict ≥ 1`,
    /// `aux` is the low 32 bits of that slot's `dict_id`, with `dict` 0, `aux`
    /// is 0. F2's "codec ≠ 0 exactly when a used lane is packed" needs the
    /// kinds: the parsers check it after their entry pass.
    ///
    /// A codec-0 page (all three 0) is accepted at once: the parsers call
    /// this only when one of the three is not 0, so a codec-0 table's
    /// pages cost what they did.
    #[cold]
    pub(crate) fn check_page(
        &self,
        codec: u8,
        dict: u16,
        aux: u32,
    ) -> std::result::Result<(), &'static str> {
        let skip_aux = planted(Canary::SkipAuxCheck);
        match codec {
            0 => {
                if dict != 0 || (aux != 0 && !skip_aux) {
                    return Err("codec 0 with a dict slot or aux");
                }
            }
            CODEC_SIMDLZ => {
                if self.codec_mask & CODEC_MASK_SIMDLZ == 0 {
                    return Err("codec 4 without bit 4 of the footer's codec_mask");
                }
                let count = u16::from(self.dict_count).min(MAX_DICTS as u16);
                if dict > count {
                    return Err("dict slot above the footer's dict_count");
                }
                let want = match dict.checked_sub(1) {
                    None => 0,
                    // `dict ≤ 8`: in bounds.
                    Some(s) => self.dict_ids.get(usize::from(s)).map_or(0, |&id| id as u32),
                };
                if aux != want && !skip_aux {
                    return Err("aux is not the low 32 bits of the dict slot's dict_id");
                }
            }
            _ => return Err("trailer codec other than 0 and 4"),
        }
        Ok(())
    }
}

/// The codec byte of a key page with packed values.
pub(crate) const CODEC_SIMDLZ: u8 = crate::compress::Codec::Simdlz as u8;

/// The bit of the footer's `codec_mask` set when some key page has trailer
/// codec 4: bit `n` stands for codec `n`.
pub const CODEC_MASK_SIMDLZ: u8 = 1 << CODEC_SIMDLZ;

/// The most dictionaries a table's directory holds.
pub const MAX_DICTS: usize = 8;

/// A large reference, its bounds checked by the parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LargeRef {
    /// Relative to the large region's first page.
    pub first_page: u32,
    pub len: u32,
    pub check: u64,
}

impl LargeRef {
    /// 64 KiB segments of the value.
    fn segments(&self) -> u64 {
        u64::from(self.len).div_ceil(SEGMENT_SIZE as u64)
    }

    /// Directory pages of the extent.
    fn dir_pages(&self) -> u64 {
        self.segments().div_ceil(DIR_ENTRIES as u64)
    }

    /// Pages of the extent: directory pages and the padded segments.
    fn pages(&self) -> u64 {
        self.dir_pages() + u64::from(self.len).div_ceil(PAGE_SIZE as u64)
    }
}

/// Where an entry's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueLoc {
    /// A tombstone.
    None,
    /// Inline: bytes `start..end` of the key page.
    Inline { start: usize, end: usize },
    /// In the group's run: bytes `start..end` of the run
    /// (`rend[i-1]..rend[i]`). On an ILV page the same `rend` offsets, not
    /// shifted by the head: the bytes are `head + start..head + end` of the
    /// covered pages in order (see [`KeyPageView::ilv`]).
    Run { start: u32, end: u32 },
    /// A large extent.
    Large(LargeRef),
}

/// One entry of a parsed key page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    /// `SAME_KEY`: an older version of the previous entry's key (object-wide).
    pub same_key: bool,
    pub value: ValueLoc,
}

/// Planted bugs for the canary tests, compiled only with `RUSTFLAGS='--cfg
/// gluon_canary'`. A planted bug applies to the calling thread only.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// The builder pads each run value to a page.
        PadRunValues,
        /// The parser skips the `rhash` check of run pages.
        SkipRhash,
        /// `check_ref` takes `run_pages` from the ref, not the header (it
        /// does not compare them).
        TrustRefRun,
        /// The builder leaves an old version inline with `O = 0`.
        OldVersionInline,
        /// The builder's `tie_min_fill` never gates (the tie rule never
        /// fires).
        TieNeverGates,
        /// The builder's `tie_min_fill` always gates (the tie rule fires as
        /// at 0, whatever the setting).
        TieAlwaysGates,
        /// The builder's fill drops the payload share.
        DropFillPayload,
        /// The builder's fill drops the run share.
        DropFillRun,
        /// The builder's fill drops the `n` share.
        DropFillCount,
        /// The builder applies rule 5 to a mixed group.
        RunCapOnMixed,
        /// The builder ignores rule 5.
        RunCapIgnored,
        /// `KeyPageView::seek` returns the first entry of the head tie run,
        /// without the binary search by full key.
        K2NoTieSearch,
        /// `KeyPageView::find` and `get` do not follow a tie run past the end
        /// of the group it starts in.
        K3StopAtGroupEnd,
        /// The table builder never sets `CONT_NEXT` on a key page ("a builder
        /// that forgets `CONT_NEXT`").
        MissingContNext,
        /// Tree descent does not check a child index page's `ilevel` against
        /// its parent's level − 1; it takes the level from the page, so
        /// nothing bounds its steps ("a reader without the child-level
        /// check").
        DescentNoLevelCheck,
        /// The table reader takes a group's `run_pages` from its index level 0
        /// entry (`run`), not from the key page's header, and does not compare
        /// the two.
        RunFromIndex,
        /// A whole-group read verifies its read-through pages (`rhash`,
        /// counted in `page_checks`).
        VerifyReadThrough,
        /// A whole-group read admits its read-through pages.
        AdmitReadThrough,
        /// A frame read on the point path is admitted before it is verified (a
        /// frame that fails verification stays resident).
        AdmitBeforeVerify,
        /// A spare frame is reused without the uniqueness check, simulated by
        /// admitting the spare's old bytes for the page read.
        SpareSkipsUniqueness,
        /// The batched tag pass (four keys at a time) skips its last lane.
        TagPassSkipsLastLane,
        /// The full check's key stitch drops the last byte of a 16-byte key
        /// (the key it hashes is 15 bytes), so a good page's tag check fails.
        StitchDropsLastByte16,
        /// The cache's insert skips its existing-key check, so a key inserted
        /// twice is charged and linked twice.
        CacheInsertSkipsExisting,
        /// A key page's checksum is recorded as verified when K1 passes,
        /// before the rest of the full check runs.
        VerifiedRecordedAtK1,
        /// A later read compares the page's trailer with the recorded checksum
        /// without computing K1 over the page.
        VerifiedTrustsTrailer,
        /// A test hook rather than a bug: on this thread, the K1 checksum
        /// computed for a key page on the get path stands as 0 (no real page
        /// can be built with a K1 of 0). A page whose trailer is 0 then passes
        /// K1, and the `recorded != 0` sentinel alone keeps it from the
        /// identity check on a fresh table.
        KeyPageK1Zero,
        /// A get on a shell falls back to loading the table's whole metadata
        /// region.
        ShellReloadsRegion,
        /// A promotion may evict other tables to make room.
        PromotionEvicts,
        /// A filter page not in the block cache counts as "absent".
        FilterMissIsAbsent,
        /// Descent skips a rule (a child's last entry equals the parent's
        /// separator).
        DescentSkipsSeparator,
        /// Descent skips a rule (a child's first entry follows the bound
        /// carried down).
        DescentSkipsLowerBound,
        /// The next-page step (and the iterator's level 0 page crossing) skips
        /// `order_across`.
        SuccessorSkipsOrder,
        /// Metadata pages are admitted `Normal`, not `Meta`.
        MetaAdmittedNormal,
        /// The shell charge omits the root frame.
        ShellChargeOmitsRoot,
        /// `DbIter`'s resolution ignores the read seq and takes each key's
        /// newest version.
        IterIgnoresSnapshot,
        /// A visible tombstone advances to the key's next version instead of
        /// skipping the key (an older version reappears).
        IterTombstoneAdvances,
        /// `DbIter` treats `upper_bound` as inclusive.
        IterUpperInclusive,
        /// The purge ignores the deferred inputs' `Weak` counts and deletes
        /// inputs a reader still holds.
        PurgeIgnoresWeak,
        /// A compaction hands its inputs to the deferred list before its
        /// manifest edit is synced.
        DeferBeforeEditSynced,
        /// A flush does not `retire` the memtable it drops.
        RetireSkipped,
        /// `retire` charges the reader-held share without releasing the
        /// memtables counter.
        RetireKeepsMemtableCharge,
        /// The reverse resolver keeps a key's oldest visible version instead
        /// of its newest.
        RevKeepsOldest,
        /// The reverse resolver decides a key at a key-page boundary without
        /// the previous page (it ignores `CONT_PREV`): the pending canary.
        RevIgnoresContPrev,
        /// The reverse merge orders equal user keys by source alone (it
        /// ignores the seq).
        RevMergeIgnoresSeq,
        /// A direction switch does not skip the current key (it is returned
        /// twice).
        RevSwitchNoSkip,
        /// The reverse read-ahead span starts at the needed group instead of
        /// ending at it.
        RevSpanStartsAtGroup,
        /// The reverse table walk skips the `CONT_NEXT` = `CONT_PREV` check.
        RevSkipsContCheck,
        /// The memtable's reverse refill restarts at its position inclusive (a
        /// duplicate entry).
        MemRevInclusive,
        /// A flush drops the point versions only a registered iterator needs.
        FlushPointsIgnoreIters,
        /// A flush prunes the range tombstones only a registered iterator
        /// needs.
        FlushRangesIgnoreIters,
        /// `Db::iter` loads its seq before it takes the lock it registers it
        /// under.
        IterSeqOutsideLock,
        /// An iterator that goes on in the table of a handed-over memtable
        /// skips the versions of its key it had not read yet.
        IterResumeSkipsKey,
        /// The fragmenter's `insert` keeps only the newest sequence of each
        /// fragment it adds to.
        SingleSeqFragment,
        /// `MemFrags::insert` prunes the lists of the leaves it rewrites to
        /// their newest sequence.
        PruneInMemtable,
        /// `cover` treats a fragment's `end` as inclusive.
        InclusiveEnd,
        /// `cover` treats a key shorter than the starts' common prefix, that
        /// is a prefix of it, as equal to the prefix (it searches the empty
        /// rest of the key).
        PrefixShortKey,
        /// `cover` treats a key that diverges above the starts' common prefix
        /// as below every start.
        PrefixAboveAsBelow,
        /// `TableBounds` treats an `Exclusive` end as `Inclusive`.
        ExclusiveAsInclusive,
        /// `next_after` compares `smallest > largest` whatever the pointer's
        /// end kind (it skips a neighbour that starts at an exclusive end).
        PointerSkipsTouching,
        /// The load skips rule 12's comparison of the extended bounds and the
        /// `rd_*` values with the manifest's tag 8 record.
        RdSkipsManifestMatch,
        /// The section's decode skips the canonical-form check (touching
        /// fragments with equal lists are accepted).
        RdAcceptsEqualTouching,
        /// Recovery's last sequence ignores `rd_max_seq` (it takes the point
        /// entries' `max_seq` only).
        RdLastSeqPointOnly,
        /// The section is decoded before its charge is taken (before
        /// `open_charged`'s `before_meta`).
        RdChargeAfterDecode,
        /// The writer stores the entry cache's `range_epoch` after it
        /// publishes `visible`. Planted on the writing thread; with it, the
        /// writer reaches `entry_cache::Point::CanaryPublished` between the
        /// publish and the epoch store.
        EpochAfterPublish,
        /// The entry cache's probe skips the epoch test (`as_of <
        /// range_epoch`). Planted on the reading thread.
        ProbeIgnoresEpoch,
        /// A get skips a source's tombstones when its filter rejects the key.
        CoverAfterFilter,
        /// A get returns a point version without comparing it with the cover
        /// of its own source.
        NoEarlyStopCompare,
        /// A scan takes a level's fragments from its point cursor's table.
        LevelFragsFromCursor,
        /// A tag 8 record written by flush or compaction carries the table's
        /// point bounds, not its extended bounds.
        BoundsIgnoreFragments,
        /// A fragment spanning an output cut goes only to the first output.
        ClipDropsPiece,
        /// `Output::record` writes `rd: None` and the output no section.
        CarryDropsFragments,
        /// A flush prunes every list to its newest sequence, ignoring live
        /// snapshots.
        FlushPruneIgnoresSnapshot,
        /// `LoadedTable::load` decodes the section before it charges it, on
        /// every path.
        RdEngineChargeAfterDecode,
        /// A frame the engine gives back to its wired frame arena goes onto
        /// the free list twice (planted on the giving thread, through
        /// `gluon_sys::WiredFrames::plant_double_handout`), so one slot can be
        /// handed out to two pages at once.
        ArenaDoubleHandout,
        /// The block cache's S3-FIFO never moves an entry from the small FIFO
        /// to the main FIFO: every entry the small FIFO evicts goes to the
        /// ghost, whatever its frequency. Planted on the thread that inserts.
        S3fifoNeverPromotes,
        /// The floor drop drops `gc_seq` although a table deeper than the
        /// output level meets the fragment's range.
        DropWithDataBeneath,
        /// The version drop tests a version against the newest covering
        /// sequence, not against `gc_seq` (the newest at or below `oldest`),
        /// so it drops versions a snapshot still reads.
        GcIgnoresOldest,
        /// The input skip uses the run's newest sequences, not `gc_seq`.
        SkipIgnoresSnapshot,
        /// The version drop reads the list after the floor drop, not `M`, so
        /// versions a dropped floor covered come back.
        GcAfterFloorDrop,
        /// The input skip compares the run's `gc_seq` with `L.max_seq` only,
        /// not with `L.rd_max_seq`.
        SkipIgnoresRdSeq,
        /// A `Corruption` a compaction reads from an input table poisons the
        /// store.
        IsolatePoisons,
        /// The compaction worker retries a pick refused for an isolated table
        /// at once, counting each refusal, while nothing changes.
        RefusalBusyLoops,
        /// A job that failed on a corrupt input leaves its outputs on disk.
        KeepsFailedOutputs,
        /// Repair's salvage finds a table's key pages through its index (root
        /// and level 0) instead of walking the group region by `p + 1 +
        /// run_pages`.
        RepairTrustsIndex,
        /// Repair drops a lost value whose key and seq are known instead of
        /// making it a point tombstone at that seq.
        RepairSkipsTombstone,
        /// Repair moves its inputs to `lost/` before `CURRENT` switches to the
        /// new manifest.
        RepairMovesBeforeCommit,
        /// The merge zeroes a version above `oldest`. Must fail
        /// `seq0_compaction`.
        Seq0AboveOldest,
        /// The merge zeroes although `Job::bottom` is false. Must fail
        /// `seq0_compaction`.
        Seq0NotBottom,
        /// The merge zeroes a kept point tombstone. Must fail
        /// `seq0_compaction`.
        Seq0Tombstone,
        /// The bottom compaction keeps the fragment floor (the floor drop does
        /// not run) while it zeroes. Must fail `seq0_compaction`.
        Seq0KeepsFloor,
        /// The merge zeroes at the bottom although `Options::lean_pages` is
        /// false. Must fail `lean_off_identity`.
        Seq0IgnoresOption,
        /// The parsers accept `NO_VEND` with `vheap_len` > 0. Must fail
        /// `novend_page`.
        NoVendIgnoresHeap,
        /// The builder leaves the table-end pad of the stream's last page
        /// non-zero.
        IlvPadNonZero,
        /// The builder seals a key page whose range ends in the partial page
        /// before that page's hash is known.
        IlvSealBeforeLastHash,
        /// A map record's `d` is one more than `p − base`.
        IlvWrongD,
        /// The builder never makes the `max_back` close.
        IlvNoMaxBackClose,
        /// The builder makes the `max_back` close lazily, at a key page's
        /// first out-of-line value.
        IlvLazyClose,
        /// The ILV page buffer grows (a plain `Vec` push) instead of being
        /// allocated once at exact capacity.
        IlvBufferGrows,
        /// A read lends the bytes of a value page it did not verify against
        /// `rhash`.
        IlvLendUnverified,
        /// A cold get through the get map lends its value from the one read at
        /// the offsets the map's record implies, without checking that the
        /// value's pages are in the read (a wrong but valid map then lends the
        /// wrong bytes).
        IlvMapRangeTrusted,
        /// The scan memo is used across a replacement of the span or
        /// carried-page buffer (its generation is not compared), so a re-read
        /// page is lent without being hashed.
        IlvStaleMemo,
        /// A memo hit is taken on the logical page alone, without comparing
        /// the lending key page's `rhash[j]` with the memo's hash (I8 is not
        /// enforced).
        IlvMemoSkipsCompare,
        /// An entry whose value touches a hole is lent before the hole is
        /// filled.
        IlvLendFromHole,
        /// The builder starts a key page's range (`head > 0`) one byte past
        /// where the previous range ended, a one-byte gap in the stream. The
        /// builder's own I6 check must turn it into a checked error that
        /// poisons the build.
        IlvBuilderStreamGap,
        /// Repair sizes an ILV input's window as a runs table's
        /// (`window_pages(runs, group_pages)`), without the 16 pages behind
        /// the cursor's key page.
        IlvRepairNoBackWindow,
        /// Repair salvages an out-of-line value of an ILV key page without
        /// hashing the covered pages it touches.
        IlvRepairSkipsRhash,
        /// Both page parsers skip the `aux` check (a key page's `aux` against
        /// the low 32 bits of its `dict` slot's `dict_id`, and `aux` = 0 with
        /// `dict` = 0). Must fail `compress_fmt_hostile`'s F4 suite.
        SkipAuxCheck,
        /// Repair salvages a packed entry by its stored bytes, as if they were
        /// the raw value (no decode).
        CcRepairLendsStored,
        /// Repair decodes a packed entry with its slot's dictionary bytes
        /// without checking them against the `dict_id`.
        CcRepairSkipsDictCheck,
        /// Repair's last covered page of an ILV value is `end / 4,096`, not
        /// `(end - 1) / 4,096`.
        IlvRepairJ1PastEnd,
        /// `unreferenced_value_bytes` clears only the page the next surviving
        /// key page carries.
        IlvRepairUnrefNextOnly,
        /// Repair's budget check leaves out the cursors' `owned` buffers.
        IlvRepairOwnedUncharged,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
    }

    /// Plants `c` on this thread (`None` clears it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}

/// Without `--cfg gluon_canary` nothing is ever planted, and every check
/// below folds to `false`.
#[cfg(not(gluon_canary))]
mod canary {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Canary {
        PadRunValues,
        SkipRhash,
        TrustRefRun,
        OldVersionInline,
        TieNeverGates,
        TieAlwaysGates,
        DropFillPayload,
        DropFillRun,
        DropFillCount,
        RunCapOnMixed,
        RunCapIgnored,
        K2NoTieSearch,
        K3StopAtGroupEnd,
        MissingContNext,
        DescentNoLevelCheck,
        RunFromIndex,
        VerifyReadThrough,
        AdmitReadThrough,
        #[allow(dead_code)]
        AdmitBeforeVerify,
        #[allow(dead_code)]
        SpareSkipsUniqueness,
        #[allow(dead_code)]
        TagPassSkipsLastLane,
        #[allow(dead_code)]
        StitchDropsLastByte16,
        #[allow(dead_code)]
        CacheInsertSkipsExisting,
        #[allow(dead_code)]
        VerifiedRecordedAtK1,
        #[allow(dead_code)]
        VerifiedTrustsTrailer,
        #[allow(dead_code)]
        KeyPageK1Zero,
        #[allow(dead_code)]
        ShellReloadsRegion,
        #[allow(dead_code)]
        PromotionEvicts,
        #[allow(dead_code)]
        FilterMissIsAbsent,
        #[allow(dead_code)]
        DescentSkipsSeparator,
        #[allow(dead_code)]
        DescentSkipsLowerBound,
        #[allow(dead_code)]
        SuccessorSkipsOrder,
        #[allow(dead_code)]
        MetaAdmittedNormal,
        #[allow(dead_code)]
        ShellChargeOmitsRoot,
        #[allow(dead_code)]
        IterIgnoresSnapshot,
        #[allow(dead_code)]
        IterTombstoneAdvances,
        #[allow(dead_code)]
        IterUpperInclusive,
        #[allow(dead_code)]
        PurgeIgnoresWeak,
        #[allow(dead_code)]
        DeferBeforeEditSynced,
        #[allow(dead_code)]
        RetireSkipped,
        #[allow(dead_code)]
        RetireKeepsMemtableCharge,
        #[allow(dead_code)]
        RevKeepsOldest,
        #[allow(dead_code)]
        RevIgnoresContPrev,
        #[allow(dead_code)]
        RevMergeIgnoresSeq,
        #[allow(dead_code)]
        RevSwitchNoSkip,
        #[allow(dead_code)]
        RevSpanStartsAtGroup,
        #[allow(dead_code)]
        RevSkipsContCheck,
        #[allow(dead_code)]
        MemRevInclusive,
        FlushPointsIgnoreIters,
        FlushRangesIgnoreIters,
        IterSeqOutsideLock,
        IterResumeSkipsKey,
        #[allow(dead_code)]
        SingleSeqFragment,
        #[allow(dead_code)]
        PruneInMemtable,
        #[allow(dead_code)]
        InclusiveEnd,
        #[allow(dead_code)]
        PrefixShortKey,
        #[allow(dead_code)]
        PrefixAboveAsBelow,
        #[allow(dead_code)]
        ExclusiveAsInclusive,
        #[allow(dead_code)]
        PointerSkipsTouching,
        #[allow(dead_code)]
        RdSkipsManifestMatch,
        #[allow(dead_code)]
        RdAcceptsEqualTouching,
        #[allow(dead_code)]
        RdLastSeqPointOnly,
        #[allow(dead_code)]
        RdChargeAfterDecode,
        #[allow(dead_code)]
        EpochAfterPublish,
        #[allow(dead_code)]
        ProbeIgnoresEpoch,
        #[allow(dead_code)]
        CoverAfterFilter,
        #[allow(dead_code)]
        NoEarlyStopCompare,
        #[allow(dead_code)]
        LevelFragsFromCursor,
        #[allow(dead_code)]
        BoundsIgnoreFragments,
        #[allow(dead_code)]
        ClipDropsPiece,
        #[allow(dead_code)]
        CarryDropsFragments,
        #[allow(dead_code)]
        FlushPruneIgnoresSnapshot,
        #[allow(dead_code)]
        RdEngineChargeAfterDecode,
        #[allow(dead_code)]
        ArenaDoubleHandout,
        #[allow(dead_code)]
        S3fifoNeverPromotes,
        #[allow(dead_code)]
        DropWithDataBeneath,
        #[allow(dead_code)]
        GcIgnoresOldest,
        #[allow(dead_code)]
        SkipIgnoresSnapshot,
        #[allow(dead_code)]
        GcAfterFloorDrop,
        #[allow(dead_code)]
        SkipIgnoresRdSeq,
        IsolatePoisons,
        RefusalBusyLoops,
        KeepsFailedOutputs,
        RepairTrustsIndex,
        RepairSkipsTombstone,
        RepairMovesBeforeCommit,
        Seq0AboveOldest,
        Seq0NotBottom,
        Seq0Tombstone,
        Seq0KeepsFloor,
        Seq0IgnoresOption,
        NoVendIgnoresHeap,
        IlvPadNonZero,
        IlvSealBeforeLastHash,
        IlvWrongD,
        IlvNoMaxBackClose,
        IlvLazyClose,
        IlvBufferGrows,
        IlvLendUnverified,
        #[allow(dead_code)]
        IlvMapRangeTrusted,
        #[allow(dead_code)]
        IlvStaleMemo,
        #[allow(dead_code)]
        IlvMemoSkipsCompare,
        #[allow(dead_code)]
        IlvLendFromHole,
        IlvBuilderStreamGap,
        IlvRepairNoBackWindow,
        IlvRepairSkipsRhash,
        SkipAuxCheck,
        #[allow(dead_code)]
        CcRepairLendsStored,
        #[allow(dead_code)]
        CcRepairSkipsDictCheck,
        #[allow(dead_code)]
        IlvRepairJ1PastEnd,
        #[allow(dead_code)]
        IlvRepairUnrefNextOnly,
        #[allow(dead_code)]
        IlvRepairOwnedUncharged,
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}

/// Whether the canary bug `c` is planted on this thread.
#[inline(always)]
pub(crate) fn planted(c: canary::Canary) -> bool {
    canary::planted() == Some(c)
}
