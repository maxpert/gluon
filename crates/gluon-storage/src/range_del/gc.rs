//! Compaction GC's cursors (slice 049e, design 05 §6.2 and §6.3).
//!
//! - [`GcCursor`]: `gc(k)` of slice 049e §2, the newest sequence at or
//!   below `oldest` of the fragment of `M` (the merged set before any
//!   floor drop) that holds `k`, or 0. It moves with the compaction's merge
//!   key, which only grows, and keeps the span it is in (a fragment, or the
//!   gap before one): a key still inside the span is answered by one
//!   compare; a key past it tries the next span (two more compares), then
//!   locates the key by `FragList::locate` (the SIMD heads search).
//! - [`Beneath`]: "nothing beneath" of §6.3, whether no table at a level
//!   deeper than the output meets a fragment's range (extended bounds,
//!   with their end kinds). One cursor per deeper level; the levels are
//!   sorted and disjoint and the fragments come in key order, so each
//!   cursor only moves forward.

use std::sync::Arc;

use crate::bounds::{QueryEnd, handle_bounds};
use crate::db::TableHandle;
use crate::key::Seq;

use super::FragList;

/// `gc` of a fragment's sequences (strictly descending): the newest at or
/// below `oldest`, or 0. With `newest` (the `GcIgnoresOldest` canary), the
/// newest sequence whatever `oldest` is.
#[inline]
fn floor_of(seqs: &[Seq], oldest: Seq, newest: bool) -> Seq {
    if newest {
        return seqs.first().copied().unwrap_or(0);
    }
    let p = seqs.partition_point(|&q| q > oldest);
    seqs.get(p).copied().unwrap_or(0)
}

/// `gc(k)` as the merge key grows (module docs).
#[derive(Debug)]
pub(crate) struct GcCursor<'a> {
    list: &'a FragList,
    oldest: Seq,
    /// The `GcIgnoresOldest` canary: every fragment's newest sequence.
    newest: bool,
    /// The span: fragment `i` when `inside`, else the gap before it (`i`
    /// may be `len()`: the gap after the last fragment).
    i: usize,
    inside: bool,
    /// The span's exclusive upper end; `None`: unbounded.
    hi: Option<&'a [u8]>,
    /// `gc` over the span.
    cur: Seq,
}

impl<'a> GcCursor<'a> {
    /// A cursor over `list` (canonical or not: sorted, disjoint), at
    /// `oldest`; `newest` plants the `GcIgnoresOldest` canary.
    pub(crate) fn new(list: &'a FragList, oldest: Seq, newest: bool) -> GcCursor<'a> {
        let mut c = GcCursor {
            list,
            oldest,
            newest,
            i: 0,
            inside: false,
            hi: None,
            cur: 0,
        };
        c.gap(0);
        c
    }

    /// The span becomes the gap before fragment `i`.
    #[inline]
    fn gap(&mut self, i: usize) {
        self.i = i;
        self.inside = false;
        self.hi = (i < self.list.len()).then(|| self.list.start(i));
        self.cur = 0;
    }

    /// The span becomes fragment `i`.
    #[inline]
    fn frag(&mut self, i: usize) {
        self.i = i;
        self.inside = true;
        self.hi = self.list.end(i);
        self.cur = floor_of(self.list.seqs(i), self.oldest, self.newest);
    }

    /// Whether `key` is below fragment `i`'s end.
    #[inline]
    fn below_end(&self, i: usize, key: &[u8]) -> bool {
        self.list.end(i).is_none_or(|e| key < e)
    }

    /// `gc(key)`. Keys come in non-decreasing order.
    #[inline]
    pub(crate) fn gc(&mut self, key: &[u8]) -> Seq {
        if self.hi.is_none_or(|h| key < h) {
            return self.cur;
        }
        self.seek(key)
    }

    /// `key` is at or past the span's end: the next span, else a search.
    fn seek(&mut self, key: &[u8]) -> Seq {
        let n = self.list.len();
        // The next span after the current one: fragment `i` after its gap,
        // or the gap after fragment `i`.
        if !self.inside {
            // `key >= start(i)`, so `i < n`.
            if self.below_end(self.i, key) {
                self.frag(self.i);
                return self.cur;
            }
        } else {
            let j = self.i + 1;
            if j >= n || key < self.list.start(j) {
                self.gap(j);
                return self.cur;
            }
            if self.below_end(j, key) {
                self.frag(j);
                return self.cur;
            }
        }
        match self.list.locate(key) {
            Ok(i) => self.frag(i),
            Err(i) => self.gap(i),
        }
        self.cur
    }
}

/// "Nothing beneath" (module docs): the deeper levels' tables, each level
/// sorted and disjoint, as the job took them from the picked version.
#[derive(Debug)]
pub(crate) struct Beneath<'a> {
    levels: &'a [Vec<Arc<TableHandle>>],
    /// Per level, the first table that does not end before the last
    /// fragment asked.
    at: Vec<usize>,
}

impl<'a> Beneath<'a> {
    pub(crate) fn new(levels: &'a [Vec<Arc<TableHandle>>]) -> Beneath<'a> {
        Beneath {
            levels,
            at: vec![0; levels.len()],
        }
    }

    /// Whether no deeper table's extended bounds meet `[start, end)`
    /// (`end = None`: unbounded). Fragments are asked in key order.
    pub(crate) fn nothing(&mut self, start: &[u8], end: Option<&[u8]>) -> bool {
        let hi = match end {
            Some(e) => QueryEnd::Exclusive(e),
            None => QueryEnd::Unbounded,
        };
        for (level, at) in self.levels.iter().zip(self.at.iter_mut()) {
            // A table that ends before `start` meets no later fragment.
            while *at < level.len() && handle_bounds(&level[*at]).ends_before(start) {
                *at += 1;
            }
            if level
                .get(*at)
                .is_some_and(|t| handle_bounds(t).overlaps(start, hi))
            {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range_del::FragListBuilder;

    fn list(frags: &[(&str, Option<&str>, &[Seq])]) -> FragList {
        let mut b = FragListBuilder::with_capacity(frags.len(), 64, 256);
        for (s, e, q) in frags {
            b.push(s.as_bytes(), e.map(str::as_bytes), q).unwrap();
        }
        b.finish()
    }

    /// The oracle: the fragment holding `key`, by a linear scan.
    fn oracle(l: &FragList, key: &[u8], oldest: Seq) -> Seq {
        (0..l.len())
            .find(|&i| l.start(i) <= key && l.end(i).is_none_or(|e| key < e))
            .map_or(0, |i| floor_of(l.seqs(i), oldest, false))
    }

    #[test]
    fn gc_cursor_matches_a_linear_scan() {
        let l = list(&[
            ("b", Some("d"), &[9, 5, 2]),
            ("d", Some("f"), &[7]),
            ("h", Some("j"), &[3]),
            ("m", Some("p"), &[12, 4]),
            ("p", Some("q"), &[11]),
            ("t", None, &[6, 1]),
        ]);
        let keys = [
            "a", "b", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "m", "n", "o", "p", "q",
            "r", "t", "u", "z",
        ];
        for oldest in [0, 2, 4, 5, 6, 8, 10, 11, 12, 20] {
            // Every subsequence step size, so the cursor both steps and
            // searches.
            for stride in 1..=4 {
                let mut c = GcCursor::new(&l, oldest, false);
                for k in keys.iter().step_by(stride) {
                    assert_eq!(
                        c.gc(k.as_bytes()),
                        oracle(&l, k.as_bytes(), oldest),
                        "key {k}, oldest {oldest}, stride {stride}"
                    );
                }
            }
        }
    }

    #[test]
    fn gc_cursor_on_an_empty_list() {
        let l = FragList::empty();
        let mut c = GcCursor::new(&l, 10, false);
        assert_eq!(c.gc(b"a"), 0);
        assert_eq!(c.gc(b"z"), 0);
    }

    #[test]
    fn gc_cursor_canary_reads_the_newest() {
        let l = list(&[("b", Some("d"), &[9, 5])]);
        assert_eq!(GcCursor::new(&l, 6, false).gc(b"c"), 5);
        assert_eq!(GcCursor::new(&l, 6, true).gc(b"c"), 9);
    }
}
