//! The parts of a table file that do not depend on how it lays out its rows:
//! pages and their trailer, footer, filter, range tombstones, dictionaries and
//! index pages; and what the block cache holds of a table.

pub mod cached;
pub mod counters;
pub mod dict;
pub mod filter;
pub mod footer;
pub mod index;
pub mod pages;
pub mod range_dels;
pub mod refuse;
pub mod scan;
pub mod sink;
pub mod verify;

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// Path of table `number` in `dir`: `{number:016x}.gtb`.
pub fn table_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("{number:016x}.gtb"))
}

/// Whether the read path prefetches: read once per process from
/// `GLUON_PREFETCH`, where `0` turns it off (for comparisons); on otherwise.
static PREFETCH: LazyLock<bool> =
    LazyLock::new(|| std::env::var("GLUON_PREFETCH").map_or(true, |v| v.trim() != "0"));

/// Whether the read path prefetches in this process.
#[inline]
pub(crate) fn prefetch_on() -> bool {
    *PREFETCH
}
