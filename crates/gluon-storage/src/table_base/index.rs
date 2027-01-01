//! The index pages of a table: how they are written, and the
//! rules between the pages of one level.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use super::pages::*;
use super::sink::{DRAIN_PAGES, PageSink};
use crate::error::Result;
use crate::key::Seq;
use crate::page::{IndexPageBuilder, IndexPageRef, IndexPageView, PageEntry};
use crate::table::FrameRefs;

/// Writes every index level from `index_first` (level 0 over `level0`,
/// then one entry per page of the level below, until a level has one page,
/// the root) through [`IndexPageBuilder`], which lays each page out with the page
/// kernels and cuts it by the close rules. Returns
/// the index's page count and levels. `on_held` gets the bytes the index
/// builders and their refs hold, as they change (the caller charges them).
pub(crate) fn write_index<S: PageSink>(
    sink: &mut S,
    level0: &FrameRefs,
    id: ObjectIdentity,
    k: &'static Kernels,
    index_first: u32,
    on_held: &mut dyn FnMut(u64),
) -> Result<(u32, u8)> {
    /// The level being built's refs, and their keys' bytes.
    struct Up {
        refs: Vec<IndexPageRef>,
        key_bytes: usize,
    }
    impl Up {
        fn extend(&mut self, refs: impl Iterator<Item = IndexPageRef>) {
            for r in refs {
                self.key_bytes += r.last_key.capacity();
                self.refs.push(r);
            }
        }
        fn bytes(&self) -> u64 {
            (self.refs.capacity() * size_of::<IndexPageRef>() + self.key_bytes) as u64
        }
    }
    let mut next = index_first;
    let mut up = Up {
        refs: Vec::new(),
        key_bytes: 0,
    };
    let mut ib = IndexPageBuilder::new(id, k, 0, next);
    for i in 0..level0.rows() {
        let (key, seq, page) = level0.row(i);
        ib.add(key, seq, &level0.value(i), page)?;
        if ib.closed_pages() >= DRAIN_PAGES {
            ib.drain_closed(&mut |p| sink.append_pages(p))?;
        }
        up.extend(ib.drain_refs());
        on_held(ib.buffered_bytes() + up.bytes());
    }
    let mut levels: u8 = 1;
    loop {
        let (pages, refs) = ib.finish();
        sink.append_pages(&pages)?;
        up.extend(refs.into_iter());
        let n = u32::try_from(up.refs.len()).map_err(|_| invalid("the index passes 2^32 pages"))?;
        next = next
            .checked_add(n)
            .ok_or_else(|| invalid("the index passes 2^32 pages"))?;
        if up.refs.len() == 1 {
            return Ok((next - index_first, levels));
        }
        // The level below's refs, held while the next level is built over
        // them.
        let entries = std::mem::take(&mut up.refs);
        let below = (entries.capacity() * size_of::<IndexPageRef>()
            + std::mem::take(&mut up.key_bytes)) as u64;
        ib = IndexPageBuilder::new(id, k, levels, next);
        levels = levels
            .checked_add(1)
            .ok_or_else(|| invalid("the index passes 255 levels"))?;
        for e in &entries {
            ib.add(&e.last_key, e.last_seq, &[], e.page)?;
            if ib.closed_pages() >= DRAIN_PAGES {
                ib.drain_closed(&mut |p| sink.append_pages(p))?;
            }
            up.extend(ib.drain_refs());
            on_held(below + ib.buffered_bytes() + up.bytes());
        }
    }
}

/// Order of `(a, aseq)` against the next entry `(b, bseq)` across two pages
/// of one index level, given the
/// later page's `CONT_PREV`: `b` after `a` in internal order, with `CONT_PREV`
/// set exactly when the user keys are equal.
pub(crate) fn order_across(cmp_b_to_a: Ordering, aseq: Seq, bseq: Seq, cont_prev: bool) -> bool {
    match cmp_b_to_a {
        Ordering::Greater => !cont_prev,
        Ordering::Equal => cont_prev && bseq < aseq,
        Ordering::Less => false,
    }
}

/// `CONT_PREV`/`CONT_NEXT` and internal order across the pages of one
/// index level; the first page has `CONT_PREV` clear, the last `CONT_NEXT`.
pub(crate) fn check_level_links(
    views: &[IndexPageView<'_>],
    scratch: &mut PageEntry,
) -> Result<()> {
    let (Some(first), Some(last)) = (views.first(), views.last()) else {
        return Err(corrupt("an index level with no pages"));
    };
    if first.cont_prev() || last.cont_next() {
        return Err(corrupt(format!(
            "index pages {}..{}: CONT_PREV on a level's first page or CONT_NEXT on its last",
            first.page_no(),
            last.page_no()
        )));
    }
    for w in views.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.cont_next() != b.cont_prev() {
            return Err(corrupt(format!(
                "index page {}: CONT_PREV disagrees with the previous page's CONT_NEXT",
                b.page_no()
            )));
        }
        a.entry_into(a.len() - 1, scratch);
        if !order_across(
            b.cmp_key(0, &scratch.key),
            scratch.seq,
            b.seq_at(0),
            b.cont_prev(),
        ) {
            return Err(corrupt(format!(
                "index page {}: out of order with the page before",
                b.page_no()
            )));
        }
    }
    Ok(())
}
