//! Table bounds with inclusive, exclusive or unbounded ends (slice 049c,
//! design 05 §3.4).
//!
//! Every comparison of a table's bounds goes through this module, so the
//! exclusive and unbounded cases are written once: recovery's
//! `check_version`, the point-get placement (`level_table`, `lookup`,
//! `in_range`), the scan seek (`LevelIter::seek`), and compaction's picks
//! (`overlapping`, `key_range`, the round-robin pointer).
//!
//! A table's key set is `[smallest, end)`, where the end is one of:
//! - `Inclusive`: every key `<= largest` (tag 7, every table today);
//! - `Exclusive`: every key `< largest` (a range tombstone `[a, m)`);
//! - `Unbounded`: no upper end; `largest` is empty.
//!
//! The read path borrows ([`TableBounds`], no key copied on a get); a
//! union of tables and the compaction pointer own ([`Bounds`]).
//!
//! The level helpers take a sorted, disjoint level (the shape
//! `check_version` admits for L1 and deeper) and an accessor from its
//! element type to the bounds, so the unit tests drive them with synthetic
//! bounds of every end kind.

use std::cmp::Ordering;

use std::sync::Arc;

use crate::db::TableHandle;
use crate::manifest::TableMeta;
use crate::page::{Canary, planted};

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

impl QueryEnd<'_> {
    /// Whether `k` is before this end (inside a range that ends here).
    #[inline]
    fn admits(&self, k: &[u8]) -> bool {
        match *self {
            QueryEnd::Inclusive(h) => k <= h,
            QueryEnd::Exclusive(h) => k < h,
            QueryEnd::Unbounded => true,
        }
    }
}

impl<'a> TableBounds<'a> {
    /// The bounds of a manifest record: tag 7 (`rd` is `None`) is
    /// `Inclusive`; tag 8's `bound_flags` (slice 049a, design 05 §2.4) is
    /// 0 `Inclusive`, 1 `Exclusive`, 2 `Unbounded` (the manifest refuses
    /// any other value).
    #[inline]
    pub(crate) fn of(meta: &'a TableMeta) -> TableBounds<'a> {
        let end = match meta.rd.map(|r| r.bound_flags) {
            Some(1) => End::Exclusive,
            Some(2) => End::Unbounded,
            _ => End::Inclusive,
        };
        TableBounds {
            smallest: &meta.smallest,
            largest: &meta.largest,
            end,
        }
    }

    /// The end kind the comparisons read: `end`, except under the
    /// `ExclusiveAsInclusive` canary. Without `--cfg gluon_canary` this
    /// folds to `self.end`.
    #[inline(always)]
    fn kind(&self) -> End {
        if self.end == End::Exclusive && planted(Canary::ExclusiveAsInclusive) {
            End::Inclusive
        } else {
            self.end
        }
    }

    /// Whether `k` is before the table's end (ignoring `smallest`).
    #[inline(always)]
    fn below_end(&self, k: &[u8]) -> bool {
        match self.kind() {
            End::Inclusive => k <= self.largest,
            End::Exclusive => k < self.largest,
            End::Unbounded => true,
        }
    }

    /// Inclusive: smallest <= largest. Exclusive: smallest < largest. Unbounded: largest empty.
    pub(crate) fn is_valid(&self) -> bool {
        match self.kind() {
            End::Inclusive => self.smallest <= self.largest,
            End::Exclusive => self.smallest < self.largest,
            End::Unbounded => self.largest.is_empty(),
        }
    }

    /// smallest <= k, and k is before the end.
    #[inline]
    pub(crate) fn contains(&self, k: &[u8]) -> bool {
        self.smallest <= k && self.below_end(k)
    }

    /// Every key of the table is < k. Inclusive: largest < k; Exclusive: largest <= k; Unbounded: never.
    ///
    /// Written as its own match, not `!below_end(k)`: the inclusive arm is
    /// then the pre-049c `largest < k` (one `memcmp(largest, k)` whose sign
    /// is the answer), which the get path's level search runs per probe.
    #[inline(always)]
    pub(crate) fn ends_before(&self, k: &[u8]) -> bool {
        match self.kind() {
            End::Inclusive => self.largest < k,
            End::Exclusive => self.largest <= k,
            End::Unbounded => false,
        }
    }

    /// Some key is in both the table and [lo, hi).
    ///
    /// The least key of the intersection, if there is one, is the greater
    /// of the two starts; the ranges meet iff that key is before both ends.
    #[inline]
    pub(crate) fn overlaps(&self, lo: &[u8], hi: QueryEnd<'_>) -> bool {
        let start = self.smallest.max(lo);
        self.below_end(start) && hi.admits(start)
    }

    /// This table ends before `other` starts: level disjointness.
    #[inline]
    pub(crate) fn before(&self, other: &TableBounds<'_>) -> bool {
        self.ends_before(other.smallest)
    }

    /// The table's end as a query end, with its kind.
    #[inline]
    pub(crate) fn query_end(&self) -> QueryEnd<'a> {
        match self.end {
            End::Inclusive => QueryEnd::Inclusive(self.largest),
            End::Exclusive => QueryEnd::Exclusive(self.largest),
            End::Unbounded => QueryEnd::Unbounded,
        }
    }

    /// An owned copy (the compaction pointer).
    pub(crate) fn to_bounds(self) -> Bounds {
        Bounds {
            smallest: self.smallest.to_vec(),
            largest: self.largest.to_vec(),
            end: self.end,
        }
    }
}

/// Owned bounds: a union of tables (`key_range`) and the compaction pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub end: End,
}

/// The order of two ends: by key, then `Exclusive < Inclusive` at an equal
/// key; `Unbounded` above all.
fn cmp_end(a_key: &[u8], a: End, b_key: &[u8], b: End) -> Ordering {
    let rank = |e: End| match e {
        End::Exclusive => 0u8,
        End::Inclusive => 1,
        End::Unbounded => 2,
    };
    match (a, b) {
        (End::Unbounded, End::Unbounded) => Ordering::Equal,
        (End::Unbounded, _) => Ordering::Greater,
        (_, End::Unbounded) => Ordering::Less,
        _ => a_key.cmp(b_key).then(rank(a).cmp(&rank(b))),
    }
}

impl Bounds {
    pub(crate) fn as_bounds(&self) -> TableBounds<'_> {
        TableBounds {
            smallest: &self.smallest,
            largest: &self.largest,
            end: self.end,
        }
    }

    pub(crate) fn query_end(&self) -> QueryEnd<'_> {
        self.as_bounds().query_end()
    }

    /// The smallest start and the greatest end. Ends order by key, then
    /// Exclusive < Inclusive at an equal key; Unbounded is above all. None if empty.
    pub(crate) fn union<'b>(it: impl IntoIterator<Item = TableBounds<'b>>) -> Option<Bounds> {
        let mut it = it.into_iter();
        let first = it.next()?;
        let mut smallest = first.smallest;
        let (mut largest, mut end) = (first.largest, first.end);
        for t in it {
            smallest = smallest.min(t.smallest);
            if cmp_end(t.largest, t.end, largest, end) == Ordering::Greater {
                (largest, end) = (t.largest, t.end);
            }
        }
        Some(Bounds {
            smallest: smallest.to_vec(),
            largest: if end == End::Unbounded {
                Vec::new()
            } else {
                largest.to_vec()
            },
            end,
        })
    }
}

/// A manifest record's bounds: [`TableBounds::of`] as an accessor for the
/// level helpers.
#[inline(always)]
pub(crate) fn meta_bounds(meta: &TableMeta) -> TableBounds<'_> {
    TableBounds::of(meta)
}

/// A table handle's bounds, borrowed from its manifest record.
#[inline(always)]
pub(crate) fn handle_bounds(t: &Arc<TableHandle>) -> TableBounds<'_> {
    TableBounds::of(&t.meta)
}

/// The one table of a sorted, disjoint level whose bounds contain `key`.
///
/// The first table that does not end before `key`, if it starts at or
/// before `key`: no key is copied and the end is compared once per probe
/// of the binary search.
#[inline]
pub(crate) fn level_find<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    key: &[u8],
) -> Option<usize> {
    let i = level.partition_point(|t| b(t).ends_before(key));
    // The partition point does not end before `key`: `contains` is its
    // start alone.
    level.get(i).filter(|t| b(t).smallest <= key).map(|_| i)
}

/// The tables of a sorted, disjoint level that overlap `[lo, hi)`: one
/// contiguous range. Empty for an empty query.
pub(crate) fn level_overlapping<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    lo: &[u8],
    hi: QueryEnd<'_>,
) -> std::ops::Range<usize> {
    if !hi.admits(lo) {
        return 0..0;
    }
    // From the first table that does not end before `lo` to the last one
    // that starts inside the query: every valid table between holds the
    // greater of its start and `lo`, a key of the query.
    let start = level.partition_point(|t| b(t).ends_before(lo));
    let end = level.partition_point(|t| hi.admits(b(t).smallest));
    start..end.max(start)
}

/// Err(i): table i is invalid, or does not end before table i + 1 starts.
///
/// Every table's validity is checked before any pair, as `check_version`
/// did before this module.
pub(crate) fn level_check<T>(level: &[T], b: impl Fn(&T) -> TableBounds<'_>) -> Result<(), usize> {
    if let Some(i) = level.iter().position(|t| !b(t).is_valid()) {
        return Err(i);
    }
    match level.windows(2).position(|w| !b(&w[0]).before(&b(&w[1]))) {
        Some(i) => Err(i),
        None => Ok(()),
    }
}

/// The first table that `pointer` ends before; 0 (wrap) when there is none.
pub(crate) fn next_after<T>(
    level: &[T],
    b: impl Fn(&T) -> TableBounds<'_>,
    pointer: &Bounds,
) -> usize {
    let p = pointer.as_bounds();
    let i = if planted(Canary::PointerSkipsTouching) {
        level.partition_point(|t| b(t).smallest <= p.largest)
    } else {
        level.partition_point(|t| !p.before(&b(t)))
    };
    if i == level.len() { 0 } else { i }
}

#[cfg(test)]
mod tests;

/// `ends_before` is written as its own match (the get path's codegen); it
/// must stay the complement of `below_end` for every end kind.
#[cfg(test)]
mod complement {
    use super::{End, TableBounds};

    #[test]
    fn ends_before_is_not_below_end() {
        let keys: [&[u8]; 7] = [b"", b"\x00", b"a", b"a\x00", b"b", b"\xff", b"\xff\xff"];
        for end in [End::Inclusive, End::Exclusive, End::Unbounded] {
            for &largest in &keys {
                let largest = if end == End::Unbounded {
                    &b""[..]
                } else {
                    largest
                };
                let t = TableBounds {
                    smallest: b"",
                    largest,
                    end,
                };
                for &k in &keys {
                    assert_eq!(
                        t.ends_before(k),
                        !t.below_end(k),
                        "{end:?} largest={largest:?} k={k:?}"
                    );
                }
            }
        }
    }
}
