//! The span cursor: the range tombstones a scan honours, by source.
//!
//! `Db::scan`, `scan_at` and `DbIter` build one beside their merge when
//! their checks say tombstones may exist, and ask it, for each user key they
//! resolve, the newest covering sequence at or below their snapshot
//! ([`SpanCursor::seq_at`]). A key whose newest visible version is older than
//! that sequence is dead, whatever its kind. With no tombstone anywhere no
//! cursor is built.
//!
//! # Sources
//!
//! One per source of the scan that holds tombstones, newest first (the
//! rank is the index):
//!
//! - a memtable: its `MemFrags`, loaded once, after the scan's `S` (a
//!   later range delete has a sequence above `S`, so it changes no
//!   answer). A cursor that lives one call (`Db::scan`) holds it under an
//!   `ArcSwapOption` guard, so its setup writes no shared count; one that
//!   outlives the call (`DbIter`) owns an `Arc` ([`MemHeld`]);
//! - an L0 table with fragments: its `Arc<FragList>`;
//! - a level with marked tables (`Version::rd_tables`): the level itself. A
//!   level's span at `k` comes from the manifest bounds and one marked table,
//!   never from the level's point cursor: the marked table whose extended
//!   bounds contain `k` is loaded through the table cache and its list
//!   answers; with none, the span is a gap with sequence 0 that runs to the
//!   next marked table. An unmarked table is never loaded here, and a marked
//!   one only once a key inside its bounds is asked. The source holds one list
//!   at a time, and keeps it alive if the table cache evicts its table (its
//!   bytes count in the reader-held charge, [`SpanCursor::held_bytes`]).
//!
//! # Spans
//!
//! Each source keeps its span at the last key asked: a fragment (its
//! newest sequence at or below `S`) or a gap (0), by indexes into the
//! lists it holds, so nothing is copied. A key still inside the span is
//! answered by two compares; one outside it is located again by search.
//! So the cursor serves forward and reverse walks and direction switches
//! alike, with no repositioning call. The answer is a sequence compare: it
//! does not depend on the source-order invariant.

use std::sync::Arc;

use crate::bounds::TableBounds;
use crate::db::{TableHandle, Version};
use crate::error::Result;
use crate::key::Seq;
use crate::page::{Canary, planted};

use super::{FragList, MemFrags};

/// A position in a list of leaves (a `MemFrags`'s, or one `FragList`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pos {
    /// Inside fragment `i` of leaf `j`.
    Frag { j: usize, i: usize },
    /// In the gap before fragment `i` of leaf `j` (`i` may be the leaf's
    /// length: the gap after it, up to the next leaf's first start). Leaf
    /// `usize::MAX`: before the first leaf.
    Gap { j: usize, i: usize },
}

/// Where `k` lies in `leaves` (in key order, disjoint, none empty).
fn locate(leaves: &[Arc<FragList>], k: &[u8]) -> Pos {
    let n = leaves.partition_point(|l| l.start(0) <= k);
    let Some(j) = n.checked_sub(1) else {
        return Pos::Gap {
            j: usize::MAX,
            i: 0,
        };
    };
    match leaves[j].locate(k) {
        Ok(i) => Pos::Frag { j, i },
        Err(i) => Pos::Gap { j, i },
    }
}

/// Whether `k` lies at `p` in `leaves`.
fn holds(leaves: &[Arc<FragList>], p: Pos, k: &[u8]) -> bool {
    match p {
        Pos::Frag { j, i } => {
            let l = &leaves[j];
            l.start(i) <= k && l.end(i).is_none_or(|e| k < e)
        }
        Pos::Gap { j: usize::MAX, .. } => leaves.first().is_none_or(|l| k < l.start(0)),
        Pos::Gap { j, i } => {
            let l = &leaves[j];
            // Above the previous fragment's end (a gap after a fragment
            // follows a bounded end).
            let above = match i.checked_sub(1) {
                Some(p) => l.end(p).is_some_and(|e| e <= k),
                None => l.start(0) <= k,
            };
            // Below the next start: this leaf's, or the next leaf's first.
            let below = if i < l.len() {
                k < l.start(i)
            } else {
                leaves.get(j + 1).is_none_or(|n| k < n.start(0))
            };
            above && below
        }
    }
}

/// The newest sequence at or below `s` of fragment `p`, or 0 in a gap.
fn seq_of(leaves: &[Arc<FragList>], p: Pos, s: Seq) -> Seq {
    match p {
        Pos::Frag { j, i } => {
            let q = leaves[j].seqs(i);
            q.get(q.partition_point(|&x| x > s)).copied().unwrap_or(0)
        }
        Pos::Gap { .. } => 0,
    }
}

/// A list's span cache: the position of the last key asked and its
/// sequence.
#[derive(Debug, Default, Clone, Copy)]
struct Cached {
    pos: Option<(Pos, Seq)>,
}

impl Cached {
    /// `k`'s sequence in `leaves` at `s`, from the cache when `k` is still
    /// inside the span.
    #[inline]
    fn seq_at(&mut self, leaves: &[Arc<FragList>], k: &[u8], s: Seq) -> Seq {
        if let Some((p, q)) = self.pos
            && holds(leaves, p, k)
        {
            return q;
        }
        let p = locate(leaves, k);
        let q = seq_of(leaves, p, s);
        self.pos = Some((p, q));
        q
    }
}

/// A level's fragment source.
#[derive(Debug)]
struct LevelSpan {
    version: Arc<Version>,
    level: usize,
    /// The span cached: in marked table `levels[level][t]` (its list held,
    /// and the position in it), or in the gap before marked table number
    /// `m` of `rd_tables[level]` (`m` may be its length: after the last).
    at: Option<LevelAt>,
}

#[derive(Debug)]
enum LevelAt {
    Table {
        t: usize,
        list: [Arc<FragList>; 1],
        cached: Cached,
    },
    Gap {
        m: usize,
    },
}

impl LevelSpan {
    fn tables(&self) -> &[Arc<TableHandle>] {
        &self.version.levels[self.level]
    }

    fn marked(&self) -> &[usize] {
        &self.version.rd_tables[self.level]
    }

    fn bounds(&self, t: usize) -> TableBounds<'_> {
        TableBounds::of(&self.tables()[t].meta)
    }

    /// Whether the cached span still holds `k`.
    fn holds(&self, k: &[u8]) -> bool {
        match &self.at {
            None => false,
            Some(LevelAt::Table { t, .. }) => self.bounds(*t).contains(k),
            Some(LevelAt::Gap { m }) => {
                let marked = self.marked();
                let after_prev = m
                    .checked_sub(1)
                    .is_none_or(|p| self.bounds(marked[p]).ends_before(k));
                let before_next = marked.get(*m).is_none_or(|&n| k < self.bounds(n).smallest);
                after_prev && before_next
            }
        }
    }

    /// `k`'s sequence at `s`, and whether the held list changed.
    fn seq_at(&mut self, k: &[u8], s: Seq) -> Result<(Seq, bool)> {
        if !self.holds(k) {
            let changed = self.relocate(k)?;
            let q = self.answer(k, s);
            return Ok((q, changed));
        }
        Ok((self.answer(k, s), false))
    }

    fn answer(&mut self, k: &[u8], s: Seq) -> Seq {
        match &mut self.at {
            Some(LevelAt::Table { list, cached, .. }) => cached.seq_at(list, k, s),
            _ => 0,
        }
    }

    /// Finds the marked table whose extended bounds contain `k` (levels are
    /// disjoint: at most one), loads its list, or notes the gap. Returns
    /// whether the held list changed.
    fn relocate(&mut self, k: &[u8]) -> Result<bool> {
        let tables = &self.version.levels[self.level];
        let marked = &self.version.rd_tables[self.level];
        // As `bounds::level_find`, over the marked tables: the first that
        // does not end before `k`, if it starts at or before `k`.
        let m = marked.partition_point(|&t| TableBounds::of(&tables[t].meta).ends_before(k));
        let inside = marked
            .get(m)
            .is_some_and(|&t| TableBounds::of(&tables[t].meta).smallest <= k);
        if !inside {
            let changed = matches!(self.at, Some(LevelAt::Table { .. }));
            self.at = Some(LevelAt::Gap { m });
            return Ok(changed);
        }
        let t = marked[m];
        let h = &tables[t];
        if planted(Canary::LevelFragsFromCursor) && !point_range_holds(h, k)? {
            // The canary: fragments come from the table the point cursor
            // would be in, which holds `k` only between its first and last
            // entries.
            let changed = matches!(self.at, Some(LevelAt::Table { .. }));
            self.at = None;
            return Ok(changed);
        }
        if let Some(LevelAt::Table { t: held, .. }) = &self.at
            && *held == t
        {
            return Ok(false);
        }
        let list = h
            .range_dels()?
            .unwrap_or_else(|| Arc::new(FragList::empty()));
        self.at = Some(if list.is_empty() {
            LevelAt::Gap { m }
        } else {
            LevelAt::Table {
                t,
                list: [list],
                cached: Cached::default(),
            }
        });
        Ok(true)
    }

    fn held_bytes(&self) -> u64 {
        match &self.at {
            Some(LevelAt::Table { list, .. }) => list[0].memory_bytes(),
            _ => 0,
        }
    }
}

/// The `LevelFragsFromCursor` canary's view: whether `k` lies between the
/// first and last entries of `h`'s table (the point cursor's table).
fn point_range_holds(h: &Arc<TableHandle>, k: &[u8]) -> Result<bool> {
    let t = h.table()?;
    let f = t.table().footer();
    Ok(f.entries > 0 && f.smallest.as_slice() <= k && k <= f.largest.as_slice())
}

/// A memtable's list as a cursor holds it (no shared count is written for a
/// cursor that lives one call).
pub(crate) enum MemHeld {
    /// Owned: for a cursor that outlives one call (`DbIter`).
    Owned(Arc<MemFrags>),
    /// Under the memtable's `ArcSwapOption` guard
    /// ([`crate::memtable::Memtable::range_dels_guard`]): for a cursor
    /// that lives one call (`Db::scan`, `Db::scan_at`).
    Guard(arc_swap::Guard<Option<Arc<MemFrags>>>),
}

impl MemHeld {
    /// The list, `None` for a guard over no list.
    fn get(&self) -> Option<&MemFrags> {
        match self {
            MemHeld::Owned(a) => Some(a),
            MemHeld::Guard(g) => g.as_deref(),
        }
    }
}

impl std::fmt::Debug for MemHeld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple(match self {
            MemHeld::Owned(_) => "Owned",
            MemHeld::Guard(_) => "Guard",
        })
        .field(&self.get())
        .finish()
    }
}

/// One fragment source of a scan.
#[derive(Debug)]
enum Source {
    /// A memtable's list (its leaves); `get()` is `Some` (checked when it
    /// is added).
    Mem(MemHeld, Cached),
    /// An L0 table's list, as one leaf.
    List([Arc<FragList>; 1], Cached),
    /// A level with marked tables.
    Level(LevelSpan),
}

/// The span cursor (see the module docs). `Send`, not shared.
#[derive(Debug)]
pub(crate) struct SpanCursor {
    snapshot: Seq,
    sources: Vec<Source>,
    /// A level source's held list changed since [`SpanCursor::take_changed`].
    changed: bool,
}

impl SpanCursor {
    /// A cursor at `snapshot` with no source; add them newest first.
    pub(crate) fn new(snapshot: Seq) -> SpanCursor {
        SpanCursor {
            snapshot,
            sources: Vec::new(),
            changed: false,
        }
    }

    /// Adds a memtable's list (absent and empty lists are left out).
    pub(crate) fn mem(&mut self, list: MemHeld) {
        if list
            .get()
            .is_some_and(|l| !l.is_empty() && l.min_seq() <= self.snapshot)
        {
            self.sources.push(Source::Mem(list, Cached::default()));
        }
    }

    /// Adds an L0 table's list (empty lists are left out).
    pub(crate) fn table(&mut self, list: Arc<FragList>) {
        if !list.is_empty() && list.min_seq() <= self.snapshot {
            self.sources.push(Source::List([list], Cached::default()));
        }
    }

    /// Adds level `level` of `version`, if it has marked tables.
    pub(crate) fn level(&mut self, version: &Arc<Version>, level: usize) {
        if version.rd_tables.get(level).is_some_and(|m| !m.is_empty()) {
            self.sources.push(Source::Level(LevelSpan {
                version: Arc::clone(version),
                level,
                at: None,
            }));
        }
    }

    /// Whether no source holds a tombstone (the cursor is not needed).
    pub(crate) fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// The newest covering sequence at or below the snapshot of user key
    /// `k`, over every source, and the rank of the newest source that
    /// gives it (0 if none). A key whose newest visible version is below
    /// it is dead.
    pub(crate) fn seq_at(&mut self, k: &[u8]) -> Result<(Seq, usize)> {
        let s = self.snapshot;
        let mut best = (0, 0);
        for (rank, src) in self.sources.iter_mut().enumerate() {
            let q = match src {
                Source::Mem(list, cached) => {
                    let leaves = list.get().map_or(&[][..], MemFrags::leaves);
                    cached.seq_at(leaves, k, s)
                }
                Source::List(list, cached) => cached.seq_at(list, k, s),
                Source::Level(l) => {
                    let (q, changed) = l.seq_at(k, s)?;
                    self.changed |= changed;
                    q
                }
            };
            if q > best.0 {
                best = (q, rank);
            }
        }
        Ok(best)
    }

    /// The bytes of the lists the level sources hold, and of the memtable
    /// lists the cursor owns: a reader holds them beyond the table cache's
    /// charge and the memtable's, so its reader-held charge counts them.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.sources
            .iter()
            .map(|s| match s {
                Source::Level(l) => l.held_bytes(),
                Source::Mem(MemHeld::Owned(f), _) => f.bytes(),
                _ => 0,
            })
            .sum()
    }

    /// Whether a level source's held list changed since the last call.
    pub(crate) fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }
}
