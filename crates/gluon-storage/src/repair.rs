//! Offline repair of a closed store (slice 059c, `the design notes`).
//!
//! [`repair`] is a library function, like RocksDB's `RepairDB`; `gluon-fsck
//! --repair` only calls it. It salvages every entry that still verifies,
//! from every table (a damaged one page by page) and from the WAL, merges
//! them by (user key, seq) into a fresh layout in one level, installs a new
//! manifest and moves the originals to `lost/`. Originals are never
//! deleted.
//!
//! Red commit: the types below are the interface the tests
//! (`tests/repair_*.rs`) pin; [`repair`] is not implemented yet.
//!
//! # Decisions the red commit fixed (see the slice's test report)
//!
//! - **The budget.** Repair's working memory (one group per cursor, the
//!   output writer, one large value at a time) is charged to the
//!   background share of [`RepairOptions::open`]
//!   ([`crate::budget::background_reserve`]): the merge is a compaction.
//!   When the cursors' groups alone cannot fit that share, [`repair`]
//!   returns [`Error::OverBudget`] before it writes anything.
//! - **[`KeyRange`]** bounds are both inclusive (a lost key page's keys may
//!   include its neighbours' boundary keys, through tie runs); `None` is
//!   unbounded. A range-delete span `[start, end)` is reported as
//!   `lower = start`, `upper = end`.
//! - **The output level:** every output table is in one level, at least 1,
//!   and every other level is empty; which level is the implementer's.
//! - **`lost_name`:** the file name under `<dir>/lost/` an original was
//!   moved to (in a dry run, would be moved to), so a dry run's report
//!   equals a real run's except for [`RepairReport::dry_run`].

use std::path::Path;
use std::sync::Arc;

use crate::db::Options;
use crate::error::{Error, Result};
use crate::fs::Fs;

/// What [`repair`] does.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RepairOptions {
    /// The options the repaired store will be opened with: the memory
    /// budget (its background share bounds repair's working memory), the
    /// output cut (`table_bytes`), and the C/O cutoffs to use when neither
    /// a footer nor the manifest says otherwise.
    pub open: Options,
    /// Salvage and report only: no file is created, changed or moved.
    pub dry_run: bool,
    /// Take the manifest-lost path (every `*.gtb` in the directory,
    /// identity from its footer) even when the manifest reads.
    pub rebuild_manifest: bool,
}

impl RepairOptions {
    /// A real repair (not a dry run) through the manifest when it reads.
    pub fn new(open: Options) -> RepairOptions {
        RepairOptions {
            open,
            dry_run: false,
            rebuild_manifest: false,
        }
    }
}

impl Default for RepairOptions {
    fn default() -> Self {
        RepairOptions::new(Options::default())
    }
}

/// A range of user keys. Both bounds are inclusive; `None` is unbounded.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KeyRange {
    pub lower: Option<Vec<u8>>,
    pub upper: Option<Vec<u8>>,
}

impl KeyRange {
    /// Whether `key` lies in the range.
    pub fn contains(&self, key: &[u8]) -> bool {
        self.lower.as_deref().is_none_or(|l| l <= key)
            && self.upper.as_deref().is_none_or(|u| key <= u)
    }
}

/// What repair did with one input table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableRepair {
    /// The table's file number (`{number:016x}.gtb`).
    pub number: u64,
    /// Its level, when known (from the manifest); `None` on the
    /// manifest-lost path.
    pub level: Option<usize>,
    /// Point entries (puts and tombstones) salvaged whole: key, seq and
    /// value verified.
    pub entries_recovered: u64,
    /// Entries whose key and seq verified but whose value did not (a run
    /// page or a large extent). Each became a point tombstone at its seq.
    pub values_lost: u64,
    /// Key ranges whose entries were lost with their key page, one per
    /// lost key page (or run of adjacent lost key pages), bounded by the
    /// neighbouring key pages or index level 0.
    pub lost_ranges: Vec<KeyRange>,
    /// Whether any of the table's range tombstones were lost.
    pub range_dels_lost: bool,
    /// The file name under `<dir>/lost/` the original was moved to (in a
    /// dry run: would be moved to).
    pub lost_name: Option<String>,
}

/// What repair did with the WAL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalRepair {
    /// WAL records merged into the output.
    pub records_merged: u64,
    /// Bytes of the WAL chain from the first bad record to its end.
    pub bytes_lost: u64,
}

/// Why a table in the directory was left out of the repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftOutReason {
    /// Its footer names a store UUID other than the one most tables carry.
    ForeignStore,
    /// Its identity could not be read (the footer does not parse).
    UnreadableIdentity,
}

/// A table file left out of the repair (manifest-lost path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftOutTable {
    /// Its file name in the store directory.
    pub name: String,
    pub reason: LeftOutReason,
    /// The file name under `<dir>/lost/` it was moved to (would be, in a
    /// dry run); `None` when it was left where it was.
    pub lost_name: Option<String>,
}

/// What [`repair`] found and did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairReport {
    /// The manifest was rebuilt from the tables' footers (it did not read,
    /// or [`RepairOptions::rebuild_manifest`]).
    pub manifest_rebuilt: bool,
    /// The report of a dry run: nothing was written.
    pub dry_run: bool,
    /// One per input table, ascending by number.
    pub tables: Vec<TableRepair>,
    pub wal: WalRepair,
    /// Tables in the directory that were left out.
    pub left_out: Vec<LeftOutTable>,
    /// Every lost key range and every range-delete span whose fragments
    /// were lost: older versions may show through there.
    pub possible_resurrection: Vec<KeyRange>,
    /// True whenever `manifest_rebuilt`: an obsolete compaction input left
    /// on disk could bring deleted keys back (slice 059d closes this).
    pub leftover_risk: bool,
    /// The output tables' file numbers, ascending.
    pub output_tables: Vec<u64>,
    /// The highest seq seen anywhere: the new manifest's `last_seq`.
    pub last_seq: u64,
}

impl RepairReport {
    /// Whether anything at all of this store was lost: an entry or a key
    /// page, a value, a range tombstone, WAL bytes, or a table left out
    /// because its identity was unreadable. A table of another store left
    /// out is not this store's data and does not count.
    pub fn lost(&self) -> bool {
        todo!("slice 059c: RepairReport::lost")
    }

    /// The report as one JSON object (for `gluon-fsck --repair --json`):
    /// the field names above as keys, `lost` added; keys of a
    /// [`KeyRange`] as lowercase hex strings (`null` when unbounded),
    /// `LeftOutReason` as `"foreign_store"` or `"unreadable_identity"`.
    pub fn to_json(&self) -> String {
        todo!("slice 059c: RepairReport::to_json")
    }
}

/// Repairs the closed store in `dir` (see the module docs and the slice
/// spec §2). `Err` only when repair cannot run: the store is open
/// ([`Error::Busy`]), no table or WAL can be identified, the merge cannot
/// fit the budget ([`Error::OverBudget`]), or an I/O error. A failed repair
/// leaves the old store as it was.
pub fn repair(fs: Arc<dyn Fs>, dir: &Path, opts: &RepairOptions) -> Result<RepairReport> {
    let _ = (fs, dir, opts);
    Err(Error::InvalidArgument(
        "repair: not implemented (slice 059c red commit)".into(),
    ))
}
