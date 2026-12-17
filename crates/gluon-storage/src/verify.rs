//! Slice 059: `Db::verify` and `gluon-fsck` (OPS-1, read-only part).
//! See `the design notes`. The test-author adds the
//! report types' skeleton; the implementer owns this file.

/// The most problems a [`VerifyReport`] lists; [`VerifyReport::problems_total`]
/// counts every one (spec §2.1).
pub const MAX_PROBLEMS: usize = 1_000;

/// What a verify found wrong (spec §2.1, "What it checks").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProblemKind {
    /// A table the version names does not exist.
    Missing,
    /// A table's size, nonce or identity is not its `AddTable2` record's.
    Mismatch,
    /// A page's checksum (or a run page's `rhash`, a large segment's check)
    /// does not verify.
    Checksum,
    /// A page fails a structure check of the parse.
    Structure,
    /// Keys not strictly ascending across pages, or the seq-order rules.
    Order,
    /// A table's smallest or largest key, entry count or range-delete
    /// bounds are not the manifest's.
    Bounds,
    /// Two tables of L1 or deeper are unsorted or overlap.
    LevelOverlap,
    /// A damaged WAL record before the synced end.
    Wal,
}

/// One problem a verify found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// The file, by its name in the store.
    pub file: String,
    pub kind: ProblemKind,
    /// The byte offset in `file` where the problem is, when there is one.
    pub offset: Option<u64>,
    pub detail: String,
}

/// What [`crate::Db::verify`] found (spec §2.1).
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
/// [`crate::Db::verify`]. Red-commit stubs; the implementation plants them.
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
