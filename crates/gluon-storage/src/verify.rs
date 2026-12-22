//! What [`Db::verify`](crate::Db::verify) checks, and the types it reports in.
//! The `gluon-fsck` tool prints the same report.
//!
//! A verify reads a snapshot of the store's live files. It changes nothing, and
//! reads and writes go on meanwhile. It checks:
//!
//! 1. **Each table:** the file exists and has the recorded length, every page
//!    matches its checksum, the structure is sound and the keys are in order.
//! 2. **Each table against the manifest:** entry count, sequence numbers, first
//!    and last key, range deletes.
//! 3. **The levels:** from L1 down, the tables of a level do not overlap.
//! 4. **The write-ahead log:** every live segment, up to the point that was
//!    synced when the verify started.
//! 5. **The directory:** it lists the files in `lost/`, and the table and log
//!    files that the store does not use (orphans). Neither is a problem.
//!
//! A file that cannot be read is a [`Problem`] of that file, and the verify goes
//! on. A problem in a table's format names the [`Rule`] that failed, where one
//! applies.
//!
//! # Limits
//!
//! - [`VerifyReport::problems`] keeps the first [`MAX_PROBLEMS`], in the order
//!   found. [`VerifyReport::problems_total`] counts all of them.
//! - A file that a flush or a compaction is writing during the whole verify, or
//!   a replaced table that a reader still holds, can be listed as an orphan.
//!
//! # Memory
//!
//! A verify streams the data pages through one buffer of [`SCRATCH_BYTES`]. It
//! holds the index and the range deletes of one table at a time, and a log
//! record longer than the buffer whole. All of it is charged to the background
//! share of the memory budget.

// Implementation notes.
//
// [`crate::Db::verify`] pins the current version and the live WAL chain,
// then `run` checks, without writing a byte or touching the block
// cache, and with every read through the store's `Fs` as
// [`IoClass::Background`]:
//
// 1. **Each table of the version, by name:** that the file exists
//    (`Missing`) and is the manifest's length (`Mismatch`); then every
//    byte of it, re-read (`crate::table2::verify_table`): the footer
//    (bound to the manifest's identity: a footer that verifies only under
//    its own identity is `Mismatch`), the filter, the range-tombstone
//    section and the index tree (the checks `Table2::open` runs), every
//    key page against index level 0 and its neighbour (the read path's
//    checks), every run page against its `rhash`, and every large extent
//    the key pages name (`crate::page::check_large`). A page whose
//    checksum fails is `Checksum`; any other rule `Structure`, or `Order`
//    for keys out of order across key pages.
// 2. **Against the manifest:** the table's entry count, sequence range,
//    extended bounds and range-tombstone fields, as flush and compaction
//    record them (`Bounds`).
// 3. **Levels:** L1 and deeper sorted and disjoint on the tables' real
//    (extended) bounds (`LevelOverlap`).
// 4. **WAL:** every live segment up to the synced end at the start
//    (`crate::wal::verify_chain`), record by record as recovery reads it
//    (`Wal`).
// 5. **Files:** the names in `lost/`, and the table and WAL names in the
//    store that neither the pinned version nor the live chain names
//    (orphans: listed, not problems).
//
// # Memory
//
// The group and large regions and the filter stream through one scratch
// of at most [`SCRATCH_BYTES`] (1 MiB), charged to the background share
// for the whole verify, as a compaction charges its buffers. A table's
// range-tombstone section and index are read whole, as `Table2::open`
// reads them (the index is checked as one tree), and charged beside the
// scratch while that table is checked (review 1, M2): before the read,
// their pages plus what the footer implies the decoded index level 0 and
// range-tombstone list hold (`Table2::implied_bytes`, as the open charges
// before its second read); once built, before any later read, the pages
// plus the exact bytes of both (`Level0::memory_bytes`,
// `FragList::memory_bytes`); then, the pages let go, those bytes alone.
//
// The WAL (review 1, M1) is read record by record through the same
// scratch charge, only up to each segment's limit (its successor's
// `prev_end`, or the synced end for the tail): a record longer than the
// scratch is read alone and charged at its length beside it. So the WAL
// check holds at most the scratch plus the longest record.
//
// # Decisions the spec left open
//
// - An I/O error reading a file is a problem of that file (`Missing` for
//   `NotFound`, `Mismatch` for a short read, else `Structure`), not an
//   `Err`: the verify goes on.
// - A WAL segment of the live chain that is gone when the verify reads it
//   is skipped if the chain no longer holds it (a flush deleted it under
//   the verify), else `Wal`.
// - The store's directories are listed when the verify starts, so a
//   flush or compaction output created under the verify is not an
//   orphan, nor is a table of the version current at the end; an output
//   in flight across the whole verify, or a compaction input whose
//   deletion another long-lived reader defers, may still be listed.
// - `problems` keeps the first [`MAX_PROBLEMS`] in the order found:
//   tables by level (L0 newest first), then levels, then the WAL, then
//   the store's directories.
// - A directory listing that fails with anything but `NotFound` (the top
//   directory, `wal/` or `lost/`) is one `Structure` problem, its `file`
//   the directory's name in the store (`.` for the top) and its `detail`
//   the path and the error (review 1, L3). `NotFound` lists nothing.
// - `bytes_read` counts the WAL bytes read too.
//
// # ILV tables (slices IL9+IL10, design 06 §I.5.1)
//
// An ILV table (footer `ILV_TABLE`) is checked as one, never as a runs
// table: the footer (P1-P5), the get map (M1-M6 when read, M7 against
// the key pages), every key page with `FLAG_ILV` (I1-I4, by the page
// parser), every value page hashed exactly once and compared with every
// covering `rhash` entry (I5, I8), and the stream walk (I6, I7). Each such
// problem carries its [`RuleFault`]; each table whose footer verified
// gets a [`TableReport`]. Decisions the spec left open:
//
// - The footer and page parsers return their first failure; its rule is
//   read from that failure. A footer gets a P-rule only when it claims to
//   be an ILV table's (`ILV_TABLE` or a non-zero `ilv_map_pages`); a bound
//   that is not P1, P2, P3 or P5 is P4. A key page's parser failure gets
//   I1-I4 when it is one of those, else no rule (the rules every key page
//   has).
// - A value page's I5 and I8 are reported when the walk is done with it
//   (a range that does not continue it starts, or the table ends), so
//   they may follow the problems of key pages placed after it. Otherwise
//   problems are in walk order.
// - After a key page that does not verify, the walk does not know where
//   the range before ended: the next range's I6, and the pad (I7) of the
//   page that key page may have continued, are not checked. A carried page
//   whose writer did not verify is hashed when the first verified key page
//   that carries it passes.
// - I7 is not reported on a page that failed I5.
// - M1-M4 stop the map's checks at the first failure; M5 and M6 are
//   checked per record against a verified index level 0. M7 (each record
//   recomputed, and the greedy packing) runs only when M1-M6 all held and
//   level 0 verified; the map pages it needs are kept and charged with the
//   table's section and index.
// - A runs table's report has `value_pages`, `shared_pages` and
//   `padded_bytes` 0.

/// The most problems a [`VerifyReport`] lists; [`VerifyReport::problems_total`]
/// counts every one.
pub const MAX_PROBLEMS: usize = 1_000;

/// What a verify found wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProblemKind {
    /// A table the version names does not exist.
    Missing,
    /// A table's size or identity is not what the manifest records for it.
    Mismatch,
    /// A page or a segment of a large value does not match its checksum.
    Checksum,
    /// A page fails a structure check of the parse.
    Structure,
    /// Keys, or the versions of a key, are out of order.
    Order,
    /// A table's smallest or largest key, entry count or range-delete
    /// bounds are not the manifest's.
    Bounds,
    /// Two tables of L1 or deeper are unsorted or overlap.
    LevelOverlap,
    /// A damaged WAL record before the synced end, or a live segment that
    /// is damaged or another store's.
    Wal,
    /// A newer build wrote the file: bytes that verify hold a
    /// version, flag, codec, kind or op this build does not know. Not
    /// damage: nothing is lost, and a newer build reads it. Reported once
    /// per file; the rest of the file is not checked.
    UnsupportedVersion,
}

/// One problem a verify found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// The file, by its name in the store.
    pub file: String,
    /// What is wrong.
    pub kind: ProblemKind,
    /// The byte offset in `file` where the problem is, when there is one.
    pub offset: Option<u64>,
    /// What is wrong, in words.
    pub detail: String,
    /// The format rule that failed first, and where, if the problem is one
    /// that a [`Rule`] covers.
    pub rule: Option<RuleFault>,
}

/// A rule of the table format ([`RuleFault`] says where it failed).
///
/// `I` rules are about key pages and the value stream of an interleaved table,
/// `M` rules about its get map, `P` rules about its footer. `F` rules are about
/// compressed values and are reported on every table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rule {
    /// A key page has the interleaved flag exactly when its table's footer says
    /// the table is interleaved; an index page never has it.
    I1,
    /// The head of a key page's value range is well formed: its start, its
    /// reserved bytes and its page counts agree.
    I2,
    /// A key page has one page hash per value page it covers, and its sections
    /// are where its header says.
    I3,
    /// Every value page a key page covers lies inside the table's group region.
    I4,
    /// A value page matches the hash its key pages hold for it.
    I5,
    /// Each key page's value range starts where the range before it ended.
    I6,
    /// The bytes after the last range in a value page are zero.
    I7,
    /// Key pages that share a value page hold the same hash for it.
    I8,
    /// A get map page's trailer and checksum verify.
    M1,
    /// A get map page's used length is in range, and the rest of the page is
    /// zero.
    M2,
    /// A get map page holds whole records only.
    M3,
    /// The get map holds exactly one record per key page.
    M4,
    /// A get map record is well formed and agrees with the index entry of its
    /// key page.
    M5,
    /// A get map record's distance to its carried page agrees with the index.
    M6,
    /// The get map is the one its key pages give, record by record and page by
    /// page.
    M7,
    /// The footer sets no unknown flag bit.
    P1,
    /// The footer's entry count and get map size agree with the kind of table.
    P2,
    /// The table's sections follow each other without a gap, up to the footer.
    P3,
    /// Every other bound of the footer holds: magic, version, identity, counts,
    /// sizes and key order.
    P4,
    /// The footer's reserved bytes are zero.
    P5,
    /// A key page's codec is known, and the footer names it. The footer names a
    /// codec exactly when some key page uses it.
    F1,
    /// A key page names a codec exactly when it holds a compressed value.
    F2,
    /// No unused entry slot is marked as a compressed value.
    F3,
    /// A key page's dictionary slot exists, and the page names that
    /// dictionary's id.
    F4,
    /// A compressed value's stored length is in range.
    F5,
    /// A compressed value's raw length is well formed, in range and above its
    /// stored length.
    F6,
    /// A compressed value decodes to exactly its raw length.
    F7,
    /// Where a value is stored agrees with its stored length.
    F8,
    /// A compressed value's block ends exactly where the entry does.
    F9,
    /// The footer names only known codecs, and a table without a codec has no
    /// codec fields.
    F10,
    /// The footer's dictionary count and page count are in range and agree.
    F11,
    /// The dictionaries follow the large values, and the filter follows the
    /// dictionaries.
    F12,
    /// The dictionary directory covers its pages in order, without a gap,
    /// and no id repeats.
    F13,
    /// A dictionary's bytes match its id, and the rest of its last page is
    /// zero. The fault names the slot ([`RuleFault::slot`]).
    F14,
    /// The footer's value totals count stored bytes.
    F15,
    /// The footer's raw size of the compressed values is in range and exact.
    F16,
    /// The footer of a table without entries has no codec fields.
    F17,
}

/// Which rule of the table format failed, and where. Page numbers are
/// the table's logical pages (page `p` is bytes `[p × 4,096, (p + 1) ×
/// 4,096)` of the file).
///
/// | Rule | `key_page` | `other_key_page` | `page` | `count` |
/// |---|---|---|---|---|
/// | I1–I4, I6 | the failing key page | `None` | the key page | `None` |
/// | I5, covering entries agree | the first covering key page | `None` | the value page | the covering key pages |
/// | I5, entries disagree | the first covering key page whose entry differs from the page's hash | `None` | the value page | the entries that differ |
/// | I7 | the key page whose range ends in the page | `None` | the value page | `None` |
/// | I8 | the first of the first two covering key pages whose entries differ | the second | the value page | `None` |
/// | M1–M3 | `None` | `None` | the map page | `None` |
/// | M4 | `None` | `None` | the section's first map page | `None` |
/// | M5–M7 | the key page whose record fails | `None` | the map page holding the record | `None` |
/// | P1–P5 | `None` | `None` | the footer page | `None` |
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleFault {
    /// The rule that failed.
    pub rule: Rule,
    /// The key page the fault concerns, if there is one.
    pub key_page: Option<u32>,
    /// The second key page of two that disagree.
    pub other_key_page: Option<u32>,
    /// The page the fault is in.
    pub page: Option<u32>,
    /// How many key pages the fault concerns (I5 only).
    pub count: Option<u32>,
    /// The dictionary slot (`1..=8`) the fault concerns: an F14 fault's
    /// slot, and the slot of a packed value whose decode failed (0 for a
    /// value encoded with no dictionary); `None` for every other rule.
    pub slot: Option<u16>,
}

/// The counts of one table the verify checked. On a runs table only `file`,
/// `ilv` (false), `key_pages` and the entry counts (`packed_values` and the
/// fields after it) are meaningful, and `map_pages` is 0.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TableReport {
    /// The file, by its name in the store.
    pub file: String,
    /// Whether the table has the interleaved layout.
    pub ilv: bool,
    /// Key pages walked.
    pub key_pages: u64,
    /// Value pages.
    pub value_pages: u64,
    /// Value pages covered by two key pages or more.
    pub shared_pages: u64,
    /// Unused bytes at the end of value pages.
    pub padded_bytes: u64,
    /// Pages of the get map.
    pub map_pages: u64,
    /// Compressed values, each of which the verify decoded.
    pub packed_values: u64,
    /// Entries whose value is in their key page, in either layout.
    pub inline_values: u64,
    /// Entries whose value is outside their key page, in either layout.
    pub out_of_line_values: u64,
    /// Values of a compressed table that were candidates for compression but
    /// are stored raw: longer than the open options'
    /// `compression.min_value_bytes` and at most 65,536 bytes.
    pub raw_fallback_values: u64,
    /// The stored bytes of the compressed values.
    pub packed_stored_bytes: u64,
}

/// What [`crate::Db::verify`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// Tables checked.
    pub tables: u64,
    /// Table pages checked.
    pub pages: u64,
    /// Bytes read.
    pub bytes_read: u64,
    /// WAL segments checked.
    pub wal_segments: u64,
    /// WAL records checked.
    pub wal_records: u64,
    /// The names in `lost/`.
    pub lost: Vec<String>,
    /// Table-named or WAL-named files that neither the version nor the
    /// live chain names, outside `lost/`. A report, not a problem.
    pub orphans: Vec<String>,
    /// The first [`MAX_PROBLEMS`] problems.
    pub problems: Vec<Problem>,
    /// Every problem found, listed or not.
    pub problems_total: u64,
    /// The tables the store has isolated (`Db::bad_tables`), by file name.
    pub bad: Vec<String>,
    /// One per table whose footer verified, in the order checked.
    pub table_reports: Vec<TableReport>,
}

impl VerifyReport {
    /// Whether the verify found no problem (lost and orphaned files are
    /// not problems).
    pub fn is_clean(&self) -> bool {
        self.problems_total == 0 && self.problems.is_empty()
    }
}

/// Planted bugs for the slice 059 canary tests (`tests/verify_canary.rs`),
/// compiled only with `RUSTFLAGS='--cfg gluon_canary'`. A planted bug
/// applies to the calling thread only: the thread that calls
/// [`crate::Db::verify`].
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug of the verify checker.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// The checker skips every run page.
        SkipsRunPages,
        /// The checker skips the large region (value pages).
        SkipsValuePages,
        /// The checker skips the filter pages.
        SkipsFilterPages,
        /// The checker skips the index pages above level 0.
        SkipsIndexPages,
        /// The checker skips the range-delete section.
        SkipsRangeDelPages,
        /// The checker skips the WAL.
        SkipsWal,
        /// The checker stops at the first problem.
        StopsAtFirst,
        /// Review 1, L2: the checker reads in the foreground class (no
        /// `with_class(IoClass::Background, ..)`).
        ReadsForeground,
        /// Review 1, L2: the checker charges nothing to the background
        /// share (neither its scratch nor what it holds beside it).
        ChargesNothing,
        /// IL9: a shared value page's hash is compared with its first
        /// covering key page's entry only (I5 and I8 stop there).
        IlvComparesFirstSharer,
        /// IL9: the stream walk is skipped (no I6, no I7).
        IlvSkipsStreamWalk,
        /// IL9: the map is not recomputed from the key pages (no M7).
        IlvSkipsMapCanonical,
        /// IL9: a shared value page is hashed again for each covering key
        /// page, not once.
        IlvHashesPerSharer,
        /// Slice CC (C6): the checker decodes no packed value (no F6, F7
        /// or F9; `packed_values` stays 0).
        CcSkipsPackedDecode,
        /// Slice CC (C6): the checker does not check `codec_mask`
        /// exactness against the key pages (F1).
        CcSkipsCodecMaskExact,
        /// Slice CC (C6): the checker does not sum `raw_len` against the
        /// footer's `packed_raw_bytes` (F16).
        CcSkipsPackedRawExact,
        /// Slice CC (C6): the checker loads no dictionary slot (no F14).
        CcSkipsDictCheck,
        /// Slice CC (IL9+IL10 minor 4), fault injection, not a bug: every
        /// footer and page parser failure verify classifies has its text
        /// replaced by `"reworded"` before the classification. The typed
        /// rule tags must give the same rules.
        RewordsParserFaults,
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
mod canary_off {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Canary {
        SkipsRunPages,
        SkipsValuePages,
        SkipsFilterPages,
        SkipsIndexPages,
        SkipsRangeDelPages,
        SkipsWal,
        StopsAtFirst,
        ReadsForeground,
        ChargesNothing,
        // IL9.
        IlvComparesFirstSharer,
        IlvSkipsStreamWalk,
        IlvSkipsMapCanonical,
        IlvHashesPerSharer,
        // Slice CC (C6, IL9+IL10 minor 4).
        #[allow(dead_code)]
        CcSkipsPackedDecode,
        #[allow(dead_code)]
        CcSkipsCodecMaskExact,
        #[allow(dead_code)]
        CcSkipsPackedRawExact,
        #[allow(dead_code)]
        CcSkipsDictCheck,
        #[allow(dead_code)]
        RewordsParserFaults,
    }
}

#[cfg(gluon_canary)]
pub(crate) use canary::Canary;
#[cfg(not(gluon_canary))]
pub(crate) use canary_off::Canary;

/// Whether the verify canary `c` is planted on this thread.
#[inline(always)]
pub(crate) fn planted(c: Canary) -> bool {
    #[cfg(gluon_canary)]
    {
        canary::planted() == Some(c)
    }
    #[cfg(not(gluon_canary))]
    {
        let _ = c;
        false
    }
}

// ───────────────────────────── the checker ─────────────────────────────

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::bounds::{Bounds, End};
use crate::budget::{self, Charge, Ledger};
use crate::error::Result;
use crate::fs::control::IoClass;
use crate::fs::gate::with_class;
use crate::fs::{BlockBuf, Fs};
use crate::manifest::TableMeta;
use crate::page::{ObjectIdentity, PAGE_SIZE};
use crate::table2::{self, TableFacts, VerifySink};

/// The streaming scratch's size: 1 MiB.
pub const SCRATCH_BYTES: u64 = table2::VERIFY_CHUNK_PAGES as u64 * PAGE_SIZE as u64;

/// What [`run`] needs of the store: the pinned version and live chain, and
/// two views of the store as it is now (for the races with background
/// work; see the notes at the top).
pub(crate) struct Inputs<'a> {
    /// The store's file system (the I/O gate over it).
    pub fs: &'a Arc<dyn Fs>,
    pub dir: &'a Path,
    pub ledger: &'a Arc<Ledger>,
    /// The store's decoder pool, through which every packed value is decoded
    /// (charged by its fixed term).
    pub pool: &'a crate::compress::DecoderPool,
    /// The open options' `compression.min_value_bytes`, the floor
    /// [`TableReport::raw_fallback_values`] is counted against.
    pub min_value_bytes: usize,
    /// The pinned version's tables, per level (L0 newest first).
    pub levels: Vec<Vec<TableMeta>>,
    /// The live WAL segments at the start, ascending.
    pub wal_segments: Vec<u64>,
    /// The store's key, which its log is sealed with.
    pub wal_key: crate::wal::StoreKey,
    /// The synced end of the last of them at the start.
    pub wal_tail_end: u64,
    /// Whether segment `n` is still on the live chain.
    pub wal_live: &'a dyn Fn(u64) -> bool,
    /// The table numbers of the version current now.
    pub tables_now: &'a dyn Fn() -> BTreeSet<u64>,
    /// Table, log and seal file names to numbers (`db.rs`'s parsers).
    pub table_number: fn(&str) -> Option<u64>,
    pub log_number: fn(&str) -> Option<u64>,
    pub seal_number: fn(&str) -> Option<u64>,
}

/// The report being built: the cap on `problems` and the planted
/// `StopsAtFirst`.
struct Collector {
    r: VerifyReport,
}

impl Collector {
    fn push(&mut self, file: &str, kind: ProblemKind, offset: Option<u64>, detail: String) {
        self.push_rule(file, kind, offset, detail, None);
    }

    /// [`Collector::push`] with the ILV rule that failed (IL9).
    fn push_rule(
        &mut self,
        file: &str,
        kind: ProblemKind,
        offset: Option<u64>,
        detail: String,
        rule: Option<RuleFault>,
    ) {
        self.r.problems_total = self.r.problems_total.saturating_add(1);
        if self.r.problems.len() < MAX_PROBLEMS {
            self.r.problems.push(Problem {
                file: file.to_owned(),
                kind,
                offset,
                detail,
                rule,
            });
        }
    }

    /// The planted `StopsAtFirst`: stop once a problem is found.
    fn stop(&self) -> bool {
        planted(Canary::StopsAtFirst) && self.r.problems_total > 0
    }
}

/// One table's [`VerifySink`]: problems under its file name, bytes read,
/// and the charge for its section and index.
struct TableSink<'c> {
    out: &'c mut Collector,
    file: &'c str,
    charge: &'c mut Charge,
    /// Slice CC: the decoder pool.
    pool: &'c crate::compress::DecoderPool,
    /// Slice OPT1: [`Inputs::min_value_bytes`].
    min_value_bytes: usize,
    /// The bytes of `charge_meta` and `charge_codec`, beside the scratch.
    meta: u64,
    codec: u64,
}

impl TableSink<'_> {
    fn recharge(&mut self) {
        set_charge(
            self.charge,
            SCRATCH_BYTES
                .saturating_add(self.meta)
                .saturating_add(self.codec),
        );
    }
}

impl VerifySink for TableSink<'_> {
    fn problem(&mut self, kind: ProblemKind, offset: Option<u64>, detail: String) {
        self.out.push(self.file, kind, offset, detail);
    }

    fn ruled(&mut self, kind: ProblemKind, offset: Option<u64>, detail: String, rule: RuleFault) {
        self.out
            .push_rule(self.file, kind, offset, detail, Some(rule));
    }

    fn read(&mut self, bytes: u64) {
        self.out.r.bytes_read = self.out.r.bytes_read.saturating_add(bytes);
    }

    fn charge_meta(&mut self, bytes: u64) {
        self.meta = bytes;
        self.recharge();
    }

    fn charge_codec(&mut self, bytes: u64) {
        self.codec = bytes;
        self.recharge();
    }

    fn pool(&self) -> &crate::compress::DecoderPool {
        self.pool
    }

    fn min_value_bytes(&self) -> usize {
        self.min_value_bytes
    }
}

/// Makes the verify's charge `bytes` (nothing under the planted
/// `ChargesNothing`).
fn set_charge(charge: &mut Charge, bytes: u64) {
    if !planted(Canary::ChargesNothing) {
        charge.set(bytes);
    }
}

/// The kind of a problem an I/O error reading a file is.
fn io_kind(e: &io::Error) -> ProblemKind {
    match e.kind() {
        io::ErrorKind::NotFound => ProblemKind::Missing,
        io::ErrorKind::UnexpectedEof => ProblemKind::Mismatch,
        _ => ProblemKind::Structure,
    }
}

/// `{n:016x}.gtb`.
fn table_file(n: u64) -> String {
    format!("{n:016x}.gtb")
}

/// A table's real bounds, as a manifest record would give them: the
/// extended bounds and their end kind (`bound_flags` 0, 1, 2).
fn end_of(flags: u8) -> End {
    match flags {
        1 => End::Exclusive,
        2 => End::Unbounded,
        _ => End::Inclusive,
    }
}

/// What the table's own bytes say its manifest record is (as
/// `compaction::Output::record` and the flush write it): `None` when the
/// section did not decode, so its extended bounds are unknown.
fn real_bounds(f: &table2::Footer, facts: &TableFacts) -> Option<(Vec<u8>, Vec<u8>, u8)> {
    match (&f.rd, &facts.frags) {
        (None, _) => Some((f.smallest.clone(), f.largest.clone(), 0)),
        (Some(_), Some(l)) if !l.is_empty() => Some(table2::extended_bounds(f, Some(l))),
        (Some(_), Some(_)) => Some((f.smallest.clone(), f.largest.clone(), 0)),
        (Some(_), None) => None,
    }
}

/// Compares table `m`'s manifest record with its footer (`Bounds`).
fn check_record(
    out: &mut Collector,
    name: &str,
    m: &TableMeta,
    f: &table2::Footer,
    real: Option<&(Vec<u8>, Vec<u8>, u8)>,
) {
    let mut bad = |detail: String| out.push(name, ProblemKind::Bounds, None, detail);
    if m.entries != f.entries {
        bad(format!(
            "the manifest records {} entries, the table holds {}",
            m.entries, f.entries
        ));
    }
    if (m.min_seq, m.max_seq) != (f.min_seq, f.max_seq) {
        bad(format!(
            "the manifest's seqs {}..={} are not the table's {}..={}",
            m.min_seq, m.max_seq, f.min_seq, f.max_seq
        ));
    }
    match (&m.rd, &f.rd) {
        (None, None) => {}
        (Some(_), None) => {
            bad("the manifest records range tombstones (tag 8), the table has none".into())
        }
        (None, Some(_)) => bad("the table has range tombstones, the manifest records tag 7".into()),
        (Some(mr), Some(fr)) => {
            if (mr.fragments, mr.min_seq, mr.max_seq) != (fr.fragments, fr.min_seq, fr.max_seq) {
                bad(format!(
                    "the manifest's rd_fragments, rd_min_seq, rd_max_seq ({}, {}, {}) are not \
                     the table's ({}, {}, {})",
                    mr.fragments, mr.min_seq, mr.max_seq, fr.fragments, fr.min_seq, fr.max_seq
                ));
            }
        }
    }
    if let Some((smallest, largest, flags)) = real {
        let m_flags = m.rd.map_or(0, |r| r.bound_flags);
        if (&m.smallest, &m.largest, m_flags) != (smallest, largest, *flags) {
            bad(format!(
                "the manifest's bounds {:?}..{:?} (flags {m_flags}) are not the table's \
                 {:?}..{:?} (flags {flags})",
                String::from_utf8_lossy(&m.smallest),
                String::from_utf8_lossy(&m.largest),
                String::from_utf8_lossy(smallest),
                String::from_utf8_lossy(largest),
            ));
        }
    }
}

/// The checks of the notes at the top, in order; see [`crate::Db::verify`].
pub(crate) fn run(inp: Inputs<'_>) -> Result<VerifyReport> {
    let mut out = Collector {
        r: VerifyReport::default(),
    };
    // The listings first: a file a flush or compaction creates under the
    // verify is in neither.
    let fs = &**inp.fs;
    let mut failed = Vec::new();
    let mut list = |name: &'static str, path: &Path| match fs.list(path) {
        Ok(names) => names,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            failed.push((name, format!("cannot list {}: {e}", path.display())));
            Vec::new()
        }
    };
    let top = list(".", inp.dir);
    let wal = list(WAL_DIR, &inp.dir.join(WAL_DIR));
    let lost = list(LOST_DIR, &inp.dir.join(LOST_DIR));
    let listed = Listed {
        top,
        wal,
        lost,
        failed,
    };
    let scratch = if planted(Canary::ChargesNothing) {
        0
    } else {
        SCRATCH_BYTES
    };
    let mut charge = Charge::new(inp.ledger, budget::Kind::Background, scratch);
    if planted(Canary::ReadsForeground) {
        check_all(&inp, &mut out, &mut charge, listed);
    } else {
        with_class(IoClass::Background, || {
            check_all(&inp, &mut out, &mut charge, listed)
        });
    }
    drop(charge);
    out.r.lost.sort();
    out.r.orphans.sort();
    Ok(out.r)
}

/// The store's file names when the verify started.
struct Listed {
    top: Vec<String>,
    wal: Vec<String>,
    lost: Vec<String>,
    /// The listings that failed (not `NotFound`): the directory's name in
    /// the store, and the detail.
    failed: Vec<(&'static str, String)>,
}

fn check_all(inp: &Inputs<'_>, out: &mut Collector, charge: &mut Charge, listed: Listed) {
    let k = gluon_simd::kernels();
    let mut scratch: Option<BlockBuf> = None;
    // Per level, each table's real bounds (when known), in level order.
    let mut real: Vec<Vec<(String, Option<Bounds>)>> = Vec::new();
    for metas in &inp.levels {
        let mut lvl = Vec::with_capacity(metas.len());
        for m in metas {
            let name = table_file(m.number);
            let b = check_table(inp, out, charge, &mut scratch, k, m, &name);
            set_charge(charge, SCRATCH_BYTES);
            lvl.push((name, b));
            if out.stop() {
                return;
            }
        }
        real.push(lvl);
    }
    drop(scratch);
    check_levels(out, &real);
    if out.stop() {
        return;
    }
    if !planted(Canary::SkipsWal) {
        check_wal(inp, out, charge);
    }
    if out.stop() {
        return;
    }
    check_files(inp, out, listed);
}

/// Table `m`: by name, then every byte; returns its real bounds when known.
fn check_table(
    inp: &Inputs<'_>,
    out: &mut Collector,
    charge: &mut Charge,
    scratch: &mut Option<BlockBuf>,
    k: &'static gluon_simd::Kernels,
    m: &TableMeta,
    name: &str,
) -> Option<Bounds> {
    let path = inp.dir.join(name);
    let file = match inp.fs.open(&path) {
        Ok(f) => f,
        Err(e) => {
            let kind = io_kind(&e);
            let detail = if kind == ProblemKind::Missing {
                "the version names the table; the file does not exist".to_owned()
            } else {
                format!("cannot open the table: {e}")
            };
            out.push(name, kind, None, detail);
            return None;
        }
    };
    let len = file.len();
    let page = PAGE_SIZE as u64;
    if len != m.size || len == 0 || !len.is_multiple_of(page) {
        out.push(
            name,
            ProblemKind::Mismatch,
            None,
            format!(
                "the file holds {len} bytes, the manifest records {}",
                m.size
            ),
        );
        return None;
    }
    let Ok(pages) = u32::try_from(len / page) else {
        out.push(
            name,
            ProblemKind::Mismatch,
            None,
            format!("{len} bytes: more pages than a table has"),
        );
        return None;
    };
    out.r.tables += 1;
    let identity = ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    };
    let facts = {
        let mut sink = TableSink {
            out: &mut *out,
            file: name,
            charge,
            pool: inp.pool,
            min_value_bytes: inp.min_value_bytes,
            meta: 0,
            codec: 0,
        };
        table2::verify_table(&file, pages, &identity, k, scratch, &mut sink)
    };
    out.r.pages = out.r.pages.saturating_add(facts.pages);
    let f = facts.footer.as_ref()?;
    // IL9 (design 06 §I.5.1 item 7): the table's counts.
    let ilv = f.ilv_map_pages > 0;
    out.r.table_reports.push(TableReport {
        file: name.to_owned(),
        ilv,
        key_pages: u64::from(f.key_pages),
        value_pages: if ilv {
            u64::from(f.group_pages.saturating_sub(f.key_pages))
        } else {
            0
        },
        shared_pages: facts.shared_pages,
        padded_bytes: facts.padded_bytes,
        map_pages: u64::from(f.ilv_map_pages),
        // Slice CC (C6): the packed values the walk decoded.
        packed_values: facts.packed_values,
        // Slice OPT1 (ruling 1): the entries by kind, from the same walk.
        inline_values: facts.entry_counts.inline_values,
        out_of_line_values: facts.entry_counts.out_of_line_values,
        raw_fallback_values: facts.entry_counts.raw_fallback_values,
        packed_stored_bytes: facts.entry_counts.packed_stored_bytes,
    });
    let real = real_bounds(f, &facts);
    check_record(out, name, m, f, real.as_ref());
    real.map(|(smallest, largest, flags)| Bounds {
        smallest,
        largest,
        end: end_of(flags),
    })
}

/// L1 and deeper: each table valid and before the next, on real bounds.
fn check_levels(out: &mut Collector, real: &[Vec<(String, Option<Bounds>)>]) {
    for (l, tables) in real.iter().enumerate().skip(1) {
        let mut prev: Option<(&str, &Bounds)> = None;
        for (name, b) in tables {
            let Some(b) = b else { continue };
            if !b.as_bounds().is_valid() {
                out.push(
                    name,
                    ProblemKind::LevelOverlap,
                    None,
                    format!("L{l}: its smallest key is above its largest"),
                );
                continue;
            }
            if let Some((pn, pb)) = prev
                && !pb.as_bounds().before(&b.as_bounds())
            {
                out.push(
                    name,
                    ProblemKind::LevelOverlap,
                    None,
                    format!("L{l}: its keys overlap or precede those of {pn}, the table before it"),
                );
            }
            prev = Some((name, b));
        }
    }
}

/// The live chain, up to the synced end at the start, through the
/// scratch `charge` holds (the table scratch is let go by then): a record
/// longer than it is charged beside it while held.
fn check_wal(inp: &Inputs<'_>, out: &mut Collector, charge: &mut Charge) {
    let mut problems: Vec<(u64, Option<u64>, String)> = Vec::new();
    let scratch = usize::try_from(SCRATCH_BYTES).unwrap_or(usize::MAX);
    let c = crate::wal::verify_chain(
        inp.fs,
        inp.dir,
        &inp.wal_segments,
        inp.wal_key,
        inp.wal_tail_end,
        scratch,
        &mut |b| set_charge(charge, SCRATCH_BYTES.saturating_add(b)),
        inp.wal_live,
        &mut |n, at, why| problems.push((n, at, why)),
    );
    set_charge(charge, SCRATCH_BYTES);
    out.r.wal_segments = c.segments;
    out.r.wal_records = c.records;
    out.r.bytes_read = out.r.bytes_read.saturating_add(c.bytes);
    for (n, at, why) in problems {
        out.push(&format!("wal/{n:016x}.log"), ProblemKind::Wal, at, why);
    }
    for (n, at, u) in c.newer {
        let file = format!("wal/{n:016x}.log");
        let why = u.at(PathBuf::from(&file)).to_string();
        out.push(&file, ProblemKind::UnsupportedVersion, Some(at), why);
    }
}

/// `lost/` and the orphans, from the listings taken at the start.
fn check_files(inp: &Inputs<'_>, out: &mut Collector, listed: Listed) {
    for (name, detail) in listed.failed {
        out.push(name, ProblemKind::Structure, None, detail);
    }
    out.r.lost = listed.lost;
    let pinned: BTreeSet<u64> = inp.levels.iter().flatten().map(|m| m.number).collect();
    let now = (inp.tables_now)();
    for name in listed.top {
        if let Some(n) = (inp.table_number)(&name)
            && !pinned.contains(&n)
            && !now.contains(&n)
        {
            out.r.orphans.push(name);
        }
    }
    for name in listed.wal {
        let orphan = if let Some(n) = (inp.log_number)(&name) {
            !inp.wal_segments.contains(&n) && !(inp.wal_live)(n)
        } else {
            (inp.seal_number)(&name).is_some()
        };
        if orphan {
            out.r.orphans.push(format!("{WAL_DIR}/{name}"));
        }
    }
}

const LOST_DIR: &str = "lost";
const WAL_DIR: &str = "wal";
