//! Table bounds with inclusive or exclusive ends (slice 049c, design 05 §3.4).
//!
//! Red-commit stubs: the signatures of slice 049c §2 with `todo!()` bodies.
//! The implementer replaces the bodies and wires the helpers into `db.rs`,
//! `iter.rs` and `compaction.rs`.

// Red commit: nothing outside the tests calls these yet.
#![cfg_attr(not(test), allow(dead_code))]

use crate::manifest::TableMeta;

/// How a table's (or a range's) upper end is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// `largest` is the last key in the range.
    Inclusive,
    /// `largest` is the first key past the range.
    Exclusive,
    /// No upper end; `largest` is empty.
    Unbounded,
}

/// A table's bounds, borrowed from its manifest record: no copy on the read path.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableBounds<'a> {
    pub smallest: &'a [u8],
    pub largest: &'a [u8],
    pub end: End,
}

/// The upper end of a query range (a compaction's input range; later, a scan's).
#[derive(Clone, Copy, Debug)]
pub(crate) enum QueryEnd<'a> {
    Inclusive(&'a [u8]),
    Exclusive(&'a [u8]),
    Unbounded,
}

impl<'a> TableBounds<'a> {
    /// 049c: always `End::Inclusive` (tag 7). 049a makes it read tag 8's `bound_flags`.
    pub(crate) fn of(meta: &'a TableMeta) -> TableBounds<'a> {
        let _ = meta;
        todo!("slice 049c: TableBounds::of")
    }

    /// Inclusive: smallest <= largest. Exclusive: smallest < largest. Unbounded: largest empty.
    pub(crate) fn is_valid(&self) -> bool {
        todo!("slice 049c: TableBounds::is_valid")
    }

    /// smallest <= k, and k is before the end.
    pub(crate) fn contains(&self, k: &[u8]) -> bool {
        let _ = k;
        todo!("slice 049c: TableBounds::contains")
    }

    /// Every key of the table is < k. Inclusive: largest < k; Exclusive: largest <= k; Unbounded: never.
    pub(crate) fn ends_before(&self, k: &[u8]) -> bool {
        let _ = k;
        todo!("slice 049c: TableBounds::ends_before")
    }

    /// Some key is in both the table and [lo, hi).
    pub(crate) fn overlaps(&self, lo: &[u8], hi: QueryEnd<'_>) -> bool {
        let _ = (lo, hi);
        todo!("slice 049c: TableBounds::overlaps")
    }

    /// This table ends before `other` starts: level disjointness.
    pub(crate) fn before(&self, other: &TableBounds<'_>) -> bool {
        let _ = other;
        todo!("slice 049c: TableBounds::before")
    }
}

/// Owned bounds: a union of tables (`key_range`) and the compaction pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub end: End,
}

impl Bounds {
    pub(crate) fn as_bounds(&self) -> TableBounds<'_> {
        todo!("slice 049c: Bounds::as_bounds")
    }

    pub(crate) fn query_end(&self) -> QueryEnd<'_> {
        todo!("slice 049c: Bounds::query_end")
    }

    /// The smallest start and the greatest end. Ends order by key, then
    /// Exclusive < Inclusive at an equal key; Unbounded is above all. None if empty.
    pub(crate) fn union<'b>(it: impl IntoIterator<Item = TableBounds<'b>>) -> Option<Bounds> {
        let _ = it;
        todo!("slice 049c: Bounds::union")
    }
}

/// The one table of a sorted, disjoint level whose bounds contain `key`.
pub(crate) fn level_find<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    key: &[u8],
) -> Option<usize> {
    let _ = (level, b, key);
    todo!("slice 049c: level_find")
}

/// The tables of a sorted, disjoint level that overlap `[lo, hi)`: one
/// contiguous range.
pub(crate) fn level_overlapping<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    lo: &[u8],
    hi: QueryEnd<'_>,
) -> std::ops::Range<usize> {
    let _ = (level, b, lo, hi);
    todo!("slice 049c: level_overlapping")
}

/// Err(i): table i is invalid, or does not end before table i + 1 starts.
pub(crate) fn level_check<T>(level: &[T], b: impl Fn(&T) -> TableBounds<'_>) -> Result<(), usize> {
    let _ = (level, b);
    todo!("slice 049c: level_check")
}

/// The first table that `pointer` ends before; 0 (wrap) when there is none.
pub(crate) fn next_after<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    pointer: &Bounds,
) -> usize {
    let _ = (level, b, pointer);
    todo!("slice 049c: next_after")
}

#[cfg(test)]
mod tests;
