//! The fragmenter (design 05 §3.3): pure functions from fragment lists to
//! a new list. Each leaves its inputs as they were.
//!
//! Every output is built in two passes over the same items: one that
//! counts the totals ([`Totals`]), one that writes a builder sized exactly
//! to them, so a list's columns are allocated once and hold no slack.
//!
//! `insert` is a resumable generator ([`InsertGen`]) over a region of one
//! or more lists. It yields runs of untouched fragments, which the builder
//! copies column by column, and the pieces the new tombstone makes. A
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

impl Sink for Totals {
    fn piece(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]) {
        self.frags += 1;
        self.seqs += usize::from(head.is_some()) + tail.len();
        self.key_bytes += start.len() + end.map_or(0, <[u8]>::len);
    }

    fn run(&mut self, src: &FragList, a: usize, b: usize) {
        if a < b {
            self.frags += b - a;
            self.seqs += (src.seq_off[b] - src.seq_off[a]) as usize;
            self.key_bytes += (src.start_off[b] - src.start_off[a]) as usize;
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
/// inputs of `merge`, `prune`, `clip` and `canonical` are lists already
/// held in memory under the caps of design 05 §8 (at most 16 MiB a table
/// section), so this is a budget violation by the caller, not bad input.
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
        InsertGen {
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
        }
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
                Step::Enter => {
                    if self.leaf >= self.region.len() {
                        self.step = Step::Final;
                        continue;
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

/// §3.3: adds `[start, end) @ r`. Returns a new list and leaves `frags` as
/// it was. `r` goes to the front of every list it joins; gaps inside the
/// range become fragments `{r}`.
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

/// The totals of `merge(lists, _)`'s output, counted without allocating
/// (review 1, M1): what a caller charges before it merges.
pub fn merged_totals(lists: &[&FragList]) -> Totals {
    let _ = lists;
    todo!("slice 049b review 1 (M1): merged_totals")
}

/// §3.3: splits at every boundary of every input; each piece's list is the
/// descending union of the lists that cover it. Inputs may overlap in key
/// range. Sequences are unique across them in use; a repeated one is kept
/// once.
///
/// Bounded (review 1, M1): it counts the output first
/// ([`merged_totals`]) and returns [`FragError::TooLarge`], before it
/// allocates anything, when the output's columns
/// (`FragList::column_bytes` of those totals, the fence not included)
/// would pass `limit_bytes`, or when the output would pass `u32` offsets.
pub fn merge(lists: &[&FragList], limit_bytes: u64) -> std::result::Result<FragList, FragError> {
    // Red stub (review 1, M1): the count and both refusals are the
    // implementer's; this is the unbounded merge.
    let _ = limit_bytes;
    let lists: Vec<&FragList> = lists.iter().copied().filter(|l| !l.is_empty()).collect();
    match lists.as_slice() {
        [] => return Ok(FragList::empty()),
        [one] => return Ok((*one).clone()),
        _ => {}
    }
    let mut bounds: Vec<&[u8]> = Vec::with_capacity(lists.iter().map(|l| 2 * l.len()).sum());
    for l in &lists {
        for i in 0..l.len() {
            bounds.push(l.start(i));
            if let Some(e) = l.end(i) {
                bounds.push(e);
            }
        }
    }
    bounds.sort_unstable();
    bounds.dedup();
    // Each output piece: its bound index and its list in `pool`.
    let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(bounds.len());
    let mut pool: Vec<Seq> = Vec::new();
    // Per list: the first fragment that ends above the current bound.
    let mut cursor = vec![0usize; lists.len()];
    for (j, &b) in bounds.iter().enumerate() {
        let from = pool.len();
        for (l, c) in lists.iter().zip(cursor.iter_mut()) {
            while *c < l.len() && l.end(*c).is_some_and(|e| e <= b) {
                *c += 1;
            }
            // Every edge is a bound, so a fragment covers all of the piece
            // `[b, next bound)` or none of it.
            if *c < l.len() && l.start(*c) <= b {
                pool.extend_from_slice(l.seqs(*c));
            }
        }
        let piece = &mut pool[from..];
        if piece.is_empty() {
            continue;
        }
        piece.sort_unstable_by(|x, y| y.cmp(x));
        let mut w = 1;
        for r in 1..piece.len() {
            if piece[r] != piece[w - 1] {
                piece[w] = piece[r];
                w += 1;
            }
        }
        pool.truncate(from + w);
        plan.push((j, from, from + w));
    }
    Ok(build_with(|sink| {
        for &(j, a, b) in &plan {
            sink.piece(bounds[j], bounds.get(j + 1).copied(), None, &pool[a..b]);
        }
    }))
}

/// §3.3: keeps every sequence above `oldest` and the newest at or below it,
/// which is dropped too where `drop_floor(start, end)` holds; drops
/// fragments left empty. The output need not be canonical.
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

/// §3.3: the parts inside `[lo, hi)`; `None` is unbounded on that side. A
/// fragment that spans a bound is cut there, and each piece keeps the
/// whole list.
pub fn clip(frags: &FragList, lo: Option<&[u8]>, hi: Option<&[u8]>) -> FragList {
    build_with(|sink| {
        for i in 0..frags.len() {
            let s = frags.start(i);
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

/// §3.3: merges touching fragments with equal lists. Idempotent.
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
