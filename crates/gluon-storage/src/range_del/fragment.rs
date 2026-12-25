//! The fragmenter: pure functions from fragment lists to a new list. Each
//! leaves its inputs as they were.
//!
//! Every output is built in two passes over the same items: one that
//! counts the totals ([`Totals`]), one that writes a builder sized exactly
//! to them, so a list's columns are allocated once and hold no slack.
//!
//! `merge` is the one output not bounded by its inputs: its counting pass is
//! public ([`merged_totals`], which allocates nothing), and `merge` refuses,
//! before it allocates, an output above the caller's byte limit. Its two
//! passes are one sweep ([`merge_into`]) over the inputs' bounds in key order,
//! with a cursor per input, written to a counter or to the builder; the union
//! of the covering lists is copied in runs, so the sweep holds no sequence of
//! its own.
//!
//! `insert` is a resumable generator ([`InsertGen`]) over a region of one
//! or more lists. It yields runs of untouched fragments, which the builder
//! copies block by block, and the pieces the new tombstone makes. A
//! `MemFrags` insert splits its output into leaves of at most 32 by
//! replaying a copy of the generator, which allocates nothing.

use std::sync::Arc;

use gluon_simd::Kernels;

use super::{Canary, FragError, FragList, FragListBuilder, Seq, check_insert, offset_max, planted};
use crate::error::{Error, Result};

/// Where a fragmenter's output goes: a counter or a builder.
pub(super) trait Sink {
    /// One fragment whose list is `head` (if any) followed by `tail`.
    fn piece(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]);
    /// Fragments `a..b` of `src`, unchanged.
    fn run(&mut self, src: &FragList, a: usize, b: usize);
}

/// The totals of a list: what `FragListBuilder::with_capacity` takes, and
/// (through [`FragList::column_bytes`]) what its columns cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Totals {
    /// Fragments.
    pub frags: usize,
    /// Σ n_seqs.
    pub seqs: usize,
    /// Σ start and end lengths.
    pub key_bytes: usize,
}

impl Totals {
    /// Whether a list of these totals fits `u32` offsets.
    pub fn fits(&self) -> bool {
        self.key_bytes <= offset_max() && self.seqs <= offset_max()
    }

    /// An empty builder sized exactly to these totals.
    pub(super) fn builder(&self) -> FragListBuilder {
        FragListBuilder::with_capacity(self.frags, self.seqs, self.key_bytes)
    }
}

impl Totals {
    /// Adds `frags` fragments of `seqs` sequences and `key_bytes` key
    /// bytes, saturating: a count that saturates does not fit.
    #[inline]
    pub(super) fn add(&mut self, frags: usize, seqs: usize, key_bytes: usize) {
        self.frags = self.frags.saturating_add(frags);
        self.seqs = self.seqs.saturating_add(seqs);
        self.key_bytes = self.key_bytes.saturating_add(key_bytes);
    }

    /// A list's own totals.
    pub(super) fn of(l: &FragList) -> Totals {
        Totals {
            frags: l.len(),
            seqs: l.seq_count() as usize,
            key_bytes: l.key_bytes() as usize,
        }
    }

    /// [`FragList::column_bytes`] of these totals: the heap of a list's
    /// columns, without its fence.
    pub(super) fn column_bytes(&self) -> u64 {
        FragList::column_bytes(self.frags as u64, self.seqs as u64, self.key_bytes as u64)
    }
}

impl Sink for Totals {
    fn piece(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]) {
        let seqs = usize::from(head.is_some()).saturating_add(tail.len());
        self.add(1, seqs, start.len() + end.map_or(0, <[u8]>::len));
    }

    fn run(&mut self, src: &FragList, a: usize, b: usize) {
        if a < b {
            self.add(b - a, src.qo(b) - src.qo(a), src.so(b) - src.so(a));
        }
    }
}

impl Sink for FragListBuilder {
    fn piece(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]) {
        self.put(start, end, head, tail);
    }

    fn run(&mut self, src: &FragList, a: usize, b: usize) {
        self.copy_run(src, a, b);
    }
}

/// Builds a list from `emit` in two passes: count, then write.
///
/// # Panics
///
/// When the output would pass `u32::MAX` key bytes or sequences. The
/// outputs of `prune`, `clip` and `canonical` are bounded by their input
/// (a list already held in memory, under the caps of the options), so this is
/// a budget violation by the caller, not bad input. (`merge` is not bounded by
/// its inputs and returns `TooLarge` instead.)
fn build_with(emit: impl Fn(&mut dyn Sink)) -> FragList {
    let mut t = Totals::default();
    emit(&mut t);
    assert!(
        t.fits(),
        "range_del: a fragment list of {} key bytes and {} sequences is above u32 offsets",
        t.key_bytes,
        t.seqs
    );
    let mut b = t.builder();
    emit(&mut b);
    b.finish()
}

/// The smaller of two upper bounds; `None` is unbounded.
#[inline]
fn min_hi<'x>(a: Option<&'x [u8]>, b: Option<&'x [u8]>) -> Option<&'x [u8]> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(x.min(y)),
    }
}

/// `lo < hi`, with `None` the unbounded upper bound.
#[inline]
fn below(lo: &[u8], hi: Option<&[u8]>) -> bool {
    hi.is_none_or(|h| lo < h)
}

// ---------------------------------------------------------------------------
// insert

/// One output item of the generator.
#[derive(Debug, Clone, Copy)]
pub(super) enum Item<'a> {
    /// Fragments `a..b` of `src`, unchanged.
    Run {
        src: &'a FragList,
        a: usize,
        b: usize,
    },
    /// One fragment: list `head` (if any) then `tail`.
    Piece {
        start: &'a [u8],
        end: Option<&'a [u8]>,
        head: Option<Seq>,
        tail: &'a [Seq],
    },
}

impl Item<'_> {
    /// Fragments in the item.
    fn frags(&self) -> usize {
        match *self {
            Item::Run { a, b, .. } => b - a,
            Item::Piece { .. } => 1,
        }
    }

    /// Writes the item to `sink`. `newest_only` is the `PruneInMemtable`
    /// canary: every list cut to its newest sequence.
    fn emit(self, sink: &mut dyn Sink, newest_only: bool) {
        match self {
            Item::Run { src, a, b } if newest_only => {
                for i in a..b {
                    sink.piece(src.start(i), src.end(i), None, &src.seqs(i)[..1]);
                }
            }
            Item::Run { src, a, b } => sink.run(src, a, b),
            Item::Piece {
                start,
                end,
                head,
                tail,
            } => {
                let tail = match (newest_only, head) {
                    (false, _) => tail,
                    (true, Some(_)) => &[],
                    (true, None) => &tail[..tail.len().min(1)],
                };
                sink.piece(start, end, head, tail);
            }
        }
    }
}

/// The lists an insert reads, in key order: one list, or a run of
/// `MemFrags` leaves.
#[derive(Debug, Clone, Copy)]
pub(super) enum Region<'a> {
    One(&'a FragList),
    Many(&'a [Arc<FragList>]),
}

impl<'a> Region<'a> {
    fn len(self) -> usize {
        match self {
            Region::One(_) => 1,
            Region::Many(v) => v.len(),
        }
    }

    fn get(self, j: usize) -> &'a FragList {
        match self {
            Region::One(l) => l,
            Region::Many(v) => &v[j],
        }
    }
}

/// The lower edge of the next gap: the previous fragment's end.
#[derive(Debug, Clone, Copy)]
enum Prev<'a> {
    /// No fragment yet: the gap starts at the smallest key.
    NegInf,
    Key(&'a [u8]),
    /// The previous fragment is unbounded: no gap follows.
    PosInf,
}

impl<'a> Prev<'a> {
    fn after(end: Option<&'a [u8]>) -> Prev<'a> {
        end.map_or(Prev::PosInf, Prev::Key)
    }
}

/// Where the generator is within the current list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Entering list `leaf` (or past the last one).
    Enter,
    /// The run of fragments that end at or below the tombstone's start.
    Pre,
    /// The gap before fragment `i` of the middle, inside the tombstone.
    Gap,
    /// Fragment `i`'s part below the tombstone's start.
    Before,
    /// Fragment `i`'s part inside the tombstone.
    Inside,
    /// Fragment `i`'s part at or above the tombstone's end.
    After,
    /// The gap before the first fragment that starts at or above the end.
    PostGap,
    /// The run of fragments that start at or above the end.
    PostRun,
    /// The gap after the region's last fragment.
    Final,
    Done,
}

/// `insert`'s output over a region, item by item. `Copy`: a copy replays
/// the same items, which is how a `MemFrags` insert counts each leaf
/// before it writes it.
///
/// Per list, fragments `..pre` end at or below `s` and fragments `post..`
/// start at or above `e`; both are runs. Each middle fragment meets
/// `[s, e)` and yields the gap before it inside `[s, e)` as `{r}`, its
/// part below `s`, its part inside with `r` in front, and its part from
/// `e` on.
#[derive(Debug, Clone, Copy)]
pub(super) struct InsertGen<'a> {
    region: Region<'a>,
    k: &'static Kernels,
    s: &'a [u8],
    e: Option<&'a [u8]>,
    r: Seq,
    /// The `SingleSeqFragment` canary: inside pieces keep only `r`.
    single_seq: bool,
    leaf: usize,
    i: usize,
    pre: usize,
    post: usize,
    prev: Prev<'a>,
    step: Step,
}

impl<'a> InsertGen<'a> {
    pub(super) fn new(region: Region<'a>, s: &'a [u8], e: Option<&'a [u8]>, r: Seq) -> Self {
        let mut g = InsertGen {
            region,
            k: gluon_simd::kernels(),
            s,
            e,
            r,
            single_seq: planted(Canary::SingleSeqFragment),
            leaf: 0,
            i: 0,
            pre: 0,
            post: 0,
            prev: Prev::NegInf,
            step: Step::Enter,
        };
        // The first list's searches now, so every copy (the counting
        // replays) starts past them.
        g.enter();
        g
    }

    /// Step `Enter`: the next list's `pre` and `post` (two searches), or
    /// on to `Final` past the last list.
    fn enter(&mut self) {
        if self.leaf >= self.region.len() {
            self.step = Step::Final;
            return;
        }
        let l = self.region.get(self.leaf);
        self.pre = l.count_end_le(self.k, self.s);
        self.post = match self.e {
            Some(e) => l.count_start_lt(self.k, e),
            None => l.len(),
        };
        self.i = self.pre;
        self.step = Step::Pre;
    }

    /// A gap piece `[lo, hi) {r}`.
    fn fresh(&self, lo: &'a [u8], hi: Option<&'a [u8]>) -> Item<'a> {
        Item::Piece {
            start: lo,
            end: hi,
            head: Some(self.r),
            tail: &[],
        }
    }

    /// The gap from the previous fragment's end up to `hi`, inside
    /// `[s, e)`, as a piece; `hi` is at most `e`.
    fn gap(&self, hi: Option<&'a [u8]>) -> Option<Item<'a>> {
        let lo = match self.prev {
            Prev::PosInf => return None,
            Prev::NegInf => self.s,
            Prev::Key(p) => p.max(self.s),
        };
        below(lo, hi).then(|| self.fresh(lo, hi))
    }

    pub(super) fn next(&mut self) -> Option<Item<'a>> {
        loop {
            match self.step {
                Step::Enter => self.enter(),
                Step::Pre => {
                    self.step = Step::Gap;
                    if self.pre > 0 {
                        let l = self.region.get(self.leaf);
                        self.prev = Prev::after(l.end(self.pre - 1));
                        return Some(Item::Run {
                            src: l,
                            a: 0,
                            b: self.pre,
                        });
                    }
                }
                Step::Gap => {
                    if self.i >= self.post {
                        self.step = Step::PostGap;
                        continue;
                    }
                    self.step = Step::Before;
                    let fs = self.region.get(self.leaf).start(self.i);
                    if let Some(item) = self.gap(Some(fs)) {
                        return Some(item);
                    }
                }
                Step::Before => {
                    self.step = Step::Inside;
                    let l = self.region.get(self.leaf);
                    let fs = l.start(self.i);
                    // A middle fragment ends above `s`, so this part ends at `s`.
                    if fs < self.s {
                        return Some(Item::Piece {
                            start: fs,
                            end: Some(self.s),
                            head: None,
                            tail: l.seqs(self.i),
                        });
                    }
                }
                Step::Inside => {
                    self.step = Step::After;
                    let l = self.region.get(self.leaf);
                    let tail = if self.single_seq {
                        &[][..]
                    } else {
                        l.seqs(self.i)
                    };
                    // Never empty: a middle fragment meets `[s, e)`.
                    return Some(Item::Piece {
                        start: l.start(self.i).max(self.s),
                        end: min_hi(l.end(self.i), self.e),
                        head: Some(self.r),
                        tail,
                    });
                }
                Step::After => {
                    self.step = Step::Gap;
                    let l = self.region.get(self.leaf);
                    let i = self.i;
                    let fe = l.end(i);
                    self.i += 1;
                    self.prev = Prev::after(fe);
                    // A middle fragment starts below `e`, so this part starts at `e`.
                    if let Some(e) = self.e
                        && below(e, fe)
                    {
                        return Some(Item::Piece {
                            start: e,
                            end: fe,
                            head: None,
                            tail: l.seqs(i),
                        });
                    }
                }
                Step::PostGap => {
                    self.step = Step::PostRun;
                    let l = self.region.get(self.leaf);
                    if self.post < l.len()
                        && let Some(item) = self.gap(min_hi(Some(l.start(self.post)), self.e))
                    {
                        return Some(item);
                    }
                }
                Step::PostRun => {
                    self.step = Step::Enter;
                    let l = self.region.get(self.leaf);
                    let (post, n) = (self.post, l.len());
                    self.leaf += 1;
                    if post < n {
                        self.prev = Prev::after(l.end(n - 1));
                        return Some(Item::Run {
                            src: l,
                            a: post,
                            b: n,
                        });
                    }
                }
                Step::Final => {
                    self.step = Step::Done;
                    if let Some(item) = self.gap(self.e) {
                        return Some(item);
                    }
                }
                Step::Done => return None,
            }
        }
    }
}

/// The generator with runs cut to a fragment budget, so its output can be
/// split into leaves at any fragment.
#[derive(Debug, Clone, Copy)]
pub(super) struct Splitter<'a> {
    generator: InsertGen<'a>,
    pending: Option<Item<'a>>,
    newest_only: bool,
}

impl<'a> Splitter<'a> {
    /// `newest_only`: the `PruneInMemtable` canary (see [`Item::emit`]).
    pub(super) fn new(generator: InsertGen<'a>, newest_only: bool) -> Self {
        Splitter {
            generator,
            pending: None,
            newest_only,
        }
    }

    /// The next item, of at most `limit` (>= 1) fragments.
    fn next(&mut self, limit: usize) -> Option<Item<'a>> {
        let item = match self.pending.take() {
            Some(item) => item,
            None => self.generator.next()?,
        };
        match item {
            Item::Run { src, a, b } if b - a > limit => {
                self.pending = Some(Item::Run {
                    src,
                    a: a + limit,
                    b,
                });
                Some(Item::Run {
                    src,
                    a,
                    b: a + limit,
                })
            }
            other => Some(other),
        }
    }

    /// Writes the next `count` fragments (or all that are left) to `sink`.
    pub(super) fn drain(&mut self, mut count: usize, sink: &mut dyn Sink) {
        while count > 0 {
            let Some(item) = self.next(count) else {
                return;
            };
            count -= item.frags();
            item.emit(sink, self.newest_only);
        }
    }

    /// The totals of the next `count` fragments, without consuming them.
    pub(super) fn totals(&self, count: usize) -> Totals {
        let mut t = Totals::default();
        let mut replay = *self;
        replay.drain(count, &mut t);
        t
    }
}

/// Adds `[start, end) @ r`. Returns a new list and leaves `frags` as it was.
/// `r` goes to the front of every list it joins; gaps inside the range become
/// fragments `{r}`.
///
/// Needs `1 <= r <= MAX_SEQ`, `r > frags.max_seq()`, bounds of at most
/// 1,024 bytes and `start < end` when bounded; otherwise
/// `InvalidArgument`. The output of `insert` from the empty list, in
/// sequence order, is canonical: each boundary is one tombstone's edge,
/// with that tombstone on one side only.
pub fn insert(frags: &FragList, start: &[u8], end: Option<&[u8]>, r: Seq) -> Result<FragList> {
    check_insert(frags.max_seq(), start, end, r)?;
    let mut sp = Splitter::new(InsertGen::new(Region::One(frags), start, end, r), false);
    let t = sp.totals(usize::MAX);
    if !t.fits() {
        return Err(Error::InvalidArgument(
            "range tombstone list above u32 offsets".to_owned(),
        ));
    }
    let mut b = t.builder();
    sp.drain(usize::MAX, &mut b);
    Ok(b.finish())
}

// ---------------------------------------------------------------------------
// merge, prune, clip, canonical

/// Up to this many inputs, `merge` and [`merged_totals`] keep one cursor
/// per input in a stack array; above it, they find each input's fragment
/// by search at every bound. Either way, counting allocates nothing.
const MERGE_CURSORS: usize = 32;

/// Per input, the first fragment that ends above the current bound (the
/// one that covers it, or the next one).
pub(super) trait Cursors {
    /// That fragment of `lists[j]` at bound `b`; `b` never decreases from
    /// one call to the next.
    fn at(&mut self, lists: &[&FragList], j: usize, b: &[u8]) -> usize;
}

/// One cursor per input (at most [`MERGE_CURSORS`]), walked forward:
/// each moves past every fragment of its input once in a whole merge.
pub(super) struct Walk(pub(super) [usize; MERGE_CURSORS]);

impl Cursors for Walk {
    #[inline]
    fn at(&mut self, lists: &[&FragList], j: usize, b: &[u8]) -> usize {
        let l = lists[j];
        let c = &mut self.0[j];
        while *c < l.len() && l.end(*c).is_some_and(|e| e <= b) {
            *c += 1;
        }
        *c
    }
}

/// No state: each input's fragment found by its heads tree.
pub(super) struct Search(pub(super) &'static Kernels);

impl Cursors for Search {
    #[inline]
    fn at(&mut self, lists: &[&FragList], j: usize, b: &[u8]) -> usize {
        lists[j].count_end_le(self.0, b)
    }
}

/// Where `merge`'s pieces go: a counter ([`Totals`]) or a builder.
pub(super) trait MergeOut {
    /// Starts the piece `[start, end)`; `None` is unbounded.
    fn piece_open(&mut self, start: &[u8], end: Option<&[u8]>);
    /// Appends a run of the piece's list, all below the previous run.
    fn piece_run(&mut self, seqs: &[Seq]);
    /// Ends the piece.
    fn piece_close(&mut self);
}

impl MergeOut for Totals {
    #[inline]
    fn piece_open(&mut self, start: &[u8], end: Option<&[u8]>) {
        self.add(1, 0, start.len() + end.map_or(0, <[u8]>::len));
    }

    #[inline]
    fn piece_run(&mut self, seqs: &[Seq]) {
        self.add(0, seqs.len(), 0);
    }

    #[inline]
    fn piece_close(&mut self) {}
}

impl MergeOut for FragListBuilder {
    #[inline]
    fn piece_open(&mut self, start: &[u8], end: Option<&[u8]>) {
        self.open(start, end);
    }

    #[inline]
    fn piece_run(&mut self, seqs: &[Seq]) {
        self.push_seqs(seqs);
    }

    #[inline]
    fn piece_close(&mut self) {
        self.close();
    }
}

/// The merge, piece by piece, into `out`. The bounds are every start and end
/// of every input, visited in order without collecting them: the next bound is
/// the least edge above the current one over the inputs' current fragments. A
/// piece `[b, next)` that some input covers gets the descending union of the
/// covering lists ([`union_into`]). Every edge is a bound, so an input's
/// fragment covers all of a piece or none of it. Allocates nothing.
pub(super) fn merge_into<'a>(
    lists: &[&'a FragList],
    cur: &mut impl Cursors,
    out: &mut impl MergeOut,
) {
    let first = lists
        .iter()
        .filter(|l| !l.is_empty())
        .map(|&l| l.start(0))
        .min();
    let Some(mut b) = first else {
        return;
    };
    loop {
        // The least edge above `b`; `None`: no input has one.
        let mut next: Option<&'a [u8]> = None;
        let mut covered = false;
        for (j, &l) in lists.iter().enumerate() {
            let i = cur.at(lists, j, b);
            if i >= l.len() {
                continue;
            }
            let s = l.start(i);
            // Fragment `i` ends above `b`: its start is above `b`, or it
            // covers `b` and its end is the edge (none when unbounded).
            let edge = if s > b {
                Some(s)
            } else {
                covered = true;
                l.end(i)
            };
            if let Some(e) = edge {
                next = Some(next.map_or(e, |n| n.min(e)));
            }
        }
        if covered {
            out.piece_open(b, next);
            union_into(lists, cur, b, out);
            out.piece_close();
        }
        match next {
            Some(n) => b = n,
            None => return,
        }
    }
}

/// The descending union of the lists of the fragments that cover `b`,
/// written to `out` in runs: each step finds the input whose next
/// sequence is the largest and copies its sequences above every other
/// input's next one. A sequence in several lists is written once.
/// Disjoint lists take one step each.
fn union_into(lists: &[&FragList], cur: &mut impl Cursors, b: &[u8], out: &mut impl MergeOut) {
    // The last sequence written; the next one is below it.
    let mut last: Option<Seq> = None;
    loop {
        let mut best: &[Seq] = &[];
        let mut second: Option<Seq> = None;
        for (j, &l) in lists.iter().enumerate() {
            let i = cur.at(lists, j, b);
            if i >= l.len() || l.start(i) > b {
                continue;
            }
            let list = l.seqs(i);
            let rest = match last {
                Some(x) => &list[list.partition_point(|&q| q >= x)..],
                None => list,
            };
            let Some(&v) = rest.first() else {
                continue;
            };
            match best.first() {
                Some(&w) if w >= v => second = second.max(Some(v)),
                Some(&w) => {
                    second = second.max(Some(w));
                    best = rest;
                }
                None => best = rest,
            }
        }
        if best.is_empty() {
            return;
        }
        let n = match second {
            // At least one: on a tie the other copy is skipped next step.
            Some(y) => best.partition_point(|&q| q > y).max(1),
            None => best.len(),
        };
        let run = &best[..n];
        out.piece_run(run);
        last = run.last().copied();
    }
}

/// [`merge_into`] with a cursor per input on the stack, or by search above
/// [`MERGE_CURSORS`] inputs.
fn merge_any(lists: &[&FragList], out: &mut impl MergeOut) {
    if lists.len() <= MERGE_CURSORS {
        merge_into(lists, &mut Walk([0; MERGE_CURSORS]), out);
    } else {
        merge_into(lists, &mut Search(gluon_simd::kernels()), out);
    }
}

/// The one non-empty input, when there is exactly one.
fn only<'a>(lists: &[&'a FragList]) -> Option<&'a FragList> {
    let mut it = lists.iter().copied().filter(|l| !l.is_empty());
    let one = it.next()?;
    it.next().is_none().then_some(one)
}

/// The totals of [`merge`]'s output (fragments, sequences, key bytes),
/// counted without building it and without allocating. The counts saturate
/// rather than overflow; a saturated count does not [`Totals::fits`].
///
/// A merge is not bounded by its inputs: one fragment of `F` sequences
/// merged with `M` small fragments inside it gives about `2·F·M`
/// sequences. So a caller charges these totals
/// ([`FragList::column_bytes`]) to its budget before it merges.
pub fn merged_totals(lists: &[&FragList]) -> Totals {
    if let Some(one) = only(lists) {
        return Totals::of(one);
    }
    let mut t = Totals::default();
    merge_any(lists, &mut t);
    t
}

/// Splits at every boundary of every input; each piece's list is the
/// descending union of the lists that cover it. Inputs may overlap in key
/// range. Sequences are unique across them in use; a repeated one is kept
/// once. Leaves its inputs as they were.
///
/// Bounded: it counts the output first ([`merged_totals`]) and returns
/// [`FragError::TooLarge`], before it allocates anything, when the output's
/// columns (`FragList::column_bytes` of those totals, the fence not included)
/// would pass `limit_bytes`, or when the output would pass `u32` offsets
/// ([`Totals::fits`]). Otherwise it builds the list in one allocation per
/// block sized to those totals, then the fence; it holds no copy of a sequence
/// or bound, so its peak heap is its output plus what `FenceIndex::build` uses
/// while it runs. The compaction charges `merged_totals` to its budget before
/// it calls `merge`, and passes what it charged as `limit_bytes`.
pub fn merge(lists: &[&FragList], limit_bytes: u64) -> std::result::Result<FragList, FragError> {
    let t = merged_totals(lists);
    if !t.fits() || t.column_bytes() > limit_bytes {
        return Err(FragError::TooLarge);
    }
    if let Some(one) = only(lists) {
        // A flat output keeps its fence above 16, even when its one input
        // is a `MemFrags` leaf, which has none.
        return Ok(one.clone().into_flat());
    }
    let mut b = t.builder();
    merge_any(lists, &mut b);
    Ok(b.finish())
}

/// Keeps every sequence above `oldest` and the newest at or below it, which is
/// dropped too where `drop_floor(start, end)` holds; drops fragments left
/// empty. The output need not be canonical.
///
/// `drop_floor` is called once per fragment that holds a sequence at or
/// below `oldest`, in key order (a flush passes `|_, _| false`).
pub fn prune(
    frags: &FragList,
    oldest: Seq,
    mut drop_floor: impl FnMut(&[u8], Option<&[u8]>) -> bool,
) -> FragList {
    // Per fragment, how many of its sequences it keeps: decided once, so
    // the predicate runs once per fragment.
    let keep: Vec<usize> = (0..frags.len())
        .map(|i| {
            let list = frags.seqs(i);
            let above = list.partition_point(|&q| q > oldest);
            if above < list.len() && !drop_floor(frags.start(i), frags.end(i)) {
                above + 1
            } else {
                above
            }
        })
        .collect();
    build_with(|sink| {
        for (i, &m) in keep.iter().enumerate() {
            if m > 0 {
                sink.piece(frags.start(i), frags.end(i), None, &frags.seqs(i)[..m]);
            }
        }
    })
}

/// The parts inside `[lo, hi)`; `None` is unbounded on that side. A fragment
/// that spans a bound is cut there, and each piece keeps the whole list.
pub fn clip(frags: &FragList, lo: Option<&[u8]>, hi: Option<&[u8]>) -> FragList {
    // Only the fragments that meet the range are visited: a compaction clips
    // one list once for each output.
    let from = lo.map_or(0, |l| frags.locate(l).unwrap_or_else(|gap| gap));
    build_with(|sink| {
        for i in from..frags.len() {
            let s = frags.start(i);
            if !below(s, hi) {
                break;
            }
            let s = match lo {
                Some(l) if l > s => l,
                _ => s,
            };
            let e = min_hi(frags.end(i), hi);
            if below(s, e) {
                sink.piece(s, e, None, frags.seqs(i));
            }
        }
    })
}

/// Merges touching fragments with equal lists. Idempotent.
pub fn canonical(frags: &FragList) -> FragList {
    build_with(|sink| {
        let n = frags.len();
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && frags.joins(j) {
                j += 1;
            }
            sink.piece(frags.start(i), frags.end(j), None, frags.seqs(i));
            i = j + 1;
        }
    })
}
