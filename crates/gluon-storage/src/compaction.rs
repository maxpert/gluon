//! Leveled compaction (slice 005, m0-plan §P5): what to compact, and the
//! merge that writes the outputs.
//!
//! This module picks inputs and writes output tables; it touches no
//! manifest and deletes nothing. The engine (`db.rs`) commits the result:
//! it syncs the directory, appends one manifest edit that adds the outputs
//! and removes the inputs, installs the new version, and only then deletes
//! the inputs. Since slice 018 the merge runs under no engine lock, on a
//! worker thread or the caller's; only the edit and the install take the
//! state lock.
//!
//! # Picking
//!
//! - L0 → L1 when L0 holds `l0_compaction_trigger` tables (or on
//!   `Db::compact` whenever L0 is non-empty). Every L0 table is an input:
//!   L0 tables overlap, and an older one left behind could hold a version
//!   that a newer one being pushed down shadows.
//! - Ln → Ln+1 (n ≥ 1) when level n's bytes exceed
//!   `level_base_bytes × level_multiplier^(n-1)`. One table of level n is
//!   picked round-robin by key (a per-level pointer), plus every table of
//!   level n+1 that overlaps the inputs' key range.
//! - The deepest level, [`MAX_LEVELS`]` - 1`, is never compacted further.
//! - A whole level (slice 023, `Db::compact_all`): every table of level n
//!   and every table of level n+1, overlapping or not, into n+1. A full
//!   compaction runs one such pick per level, from L0 down to the deepest
//!   non-empty level, and on down while the level it reached is over its
//!   target.
//!
//! # Dropping
//!
//! The merge sees each user key's versions newest first. With `oldest` the
//! oldest seq any reader can still read at (the oldest live snapshot, or
//! the last seq if there is none):
//! - every version above `oldest` is kept;
//! - of the versions at or below `oldest`, the newest is kept and the rest
//!   are shadowed for every reader, so they are dropped;
//! - that newest one is dropped too if it is a tombstone and no level below
//!   the output holds data (`bottom`): nothing older remains for it to hide.
//!
//! [`DropRule`] is the rule. Since slice 022 a flush applies it too
//! (`Core::build_l0`), always with `bottom = false`.
//!
//! # Outputs
//!
//! An output is cut once its estimated size reaches `table_bytes`, or once
//! it holds `budget::output_key_limit(table_bytes)` distinct keys (slice 028
//! review, F6: tiny entries would otherwise pass the background reserve's
//! filter hash term; entries of 48 estimated bytes or more reach the size
//! first), and only
//! between two user keys, so one key's versions never span two outputs of a
//! level (E-B4). Outputs of one compaction are therefore sorted and
//! non-overlapping.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use crate::bounds::{self, Bounds, QueryEnd, handle_bounds};
use crate::budget::{self, Charge, Ledger};
use crate::db::{TableHandle, Version, alloc_shared};
use crate::error::{Error, Result};
use crate::fs::Fs;
use crate::iter::{MergingIter, ReadSet};
use crate::key::{Kind, MAX_KEY_LEN, Seq};
use crate::manifest::{Identity, TableMeta, TableRd};
use crate::page::{Canary, planted};
use crate::range_del::{self, FragError, FragList};
use crate::table::table_path;
use crate::table_cache::TableCache;
use crate::table2::{
    self, BuildCharge, FileSink, ObjectIdentity, PAGE_SIZE, Table2Builder, Table2Meta,
    Table2Options,
};

/// Levels L0 to L(MAX_LEVELS - 1). Level numbers are a `u8` in the
/// manifest; this bound also guarantees that triggered compaction ends
/// whatever the level sizes are.
pub(crate) const MAX_LEVELS: usize = 32;

/// Per-entry bytes added to key and value lengths when estimating an
/// output's size: the seq, the block's per-entry columns and index share.
pub(crate) const ENTRY_OVERHEAD: u64 = 16;

/// The inputs of one compaction: tables of `level` and of `level + 1`.
#[derive(Debug, Clone)]
pub(crate) struct Pick {
    /// The level the upper inputs come from; outputs go to `level + 1`.
    pub level: usize,
    /// Inputs from `level`, newest first for L0.
    pub upper: Vec<Arc<TableHandle>>,
    /// Inputs from `level + 1` that overlap the upper inputs, sorted.
    pub lower: Vec<Arc<TableHandle>>,
}

impl Pick {
    /// The output level.
    pub(crate) fn output_level(&self) -> usize {
        self.level + 1
    }
}

/// Bytes level `level` (≥ 1) may hold before it is compacted:
/// `base × multiplier^(level - 1)`, saturating.
pub(crate) fn level_target(base: u64, multiplier: u64, level: usize) -> u64 {
    let mut t = base;
    for _ in 1..level {
        t = t.saturating_mul(multiplier);
    }
    t
}

/// Total file bytes of a level.
pub(crate) fn level_bytes(tables: &[Arc<TableHandle>]) -> u64 {
    tables
        .iter()
        .fold(0u64, |acc, t| acc.saturating_add(t.meta.size))
}

/// Tables of `level` (sorted, non-overlapping) whose key range intersects
/// `[lo, hi)`, with an end of any kind (`bounds::level_overlapping`).
fn overlapping(level: &[Arc<TableHandle>], lo: &[u8], hi: QueryEnd<'_>) -> Vec<Arc<TableHandle>> {
    level[bounds::level_overlapping(level, handle_bounds, lo, hi)].to_vec()
}

/// The bounds covering `tables`; `None` if there are none.
fn key_range(tables: &[Arc<TableHandle>]) -> Option<Bounds> {
    Bounds::union(tables.iter().map(handle_bounds))
}

/// Every L0 table, and the L1 tables they overlap; `None` if L0 is empty.
pub(crate) fn pick_l0(v: &Version) -> Option<Pick> {
    let upper = v.levels.first()?.clone();
    let range = key_range(&upper)?;
    let lower = v
        .levels
        .get(1)
        .map(|l| overlapping(l, &range.smallest, range.query_end()))
        .unwrap_or_default();
    Some(Pick {
        level: 0,
        upper,
        lower,
    })
}

/// Every table of `level` and every table of `level + 1` (slice 023, one
/// step of `Db::compact_all`); `None` if `level` is empty, or is the
/// deepest level and so has nowhere to go.
///
/// Every table of `level + 1` is an input, not only those the upper
/// inputs overlap (slice 023 ruling 3), so the step rewrites the whole
/// output level at once.
pub(crate) fn pick_level(v: &Version, level: usize) -> Option<Pick> {
    if level + 1 >= MAX_LEVELS {
        return None;
    }
    let upper = v.levels.get(level).filter(|l| !l.is_empty())?.clone();
    let lower = v.levels.get(level + 1).cloned().unwrap_or_default();
    Some(Pick {
        level,
        upper,
        lower,
    })
}

/// The compaction a trigger asks for, if any: L0 by count first, then the
/// shallowest level over its target size. `pointers[n]` is the bounds of
/// the last table compacted out of level n (`None` if none was); the next
/// pick at that level is the first table its end is before, wrapping
/// around (`bounds::next_after`), and table 0 for a level never picked.
pub(crate) fn pick_triggered(
    v: &Version,
    l0_trigger: usize,
    base: u64,
    multiplier: u64,
    pointers: &[Option<Bounds>],
) -> Option<Pick> {
    if v.levels.first().is_some_and(|l0| l0.len() >= l0_trigger) {
        return pick_l0(v);
    }
    for level in 1..v.levels.len().min(MAX_LEVELS - 1) {
        let tables = &v.levels[level];
        if tables.is_empty() || level_bytes(tables) <= level_target(base, multiplier, level) {
            continue;
        }
        let i = match pointers.get(level) {
            Some(Some(p)) => bounds::next_after(tables, handle_bounds, p),
            _ => 0,
        };
        let upper = vec![Arc::clone(&tables[i])];
        let range = handle_bounds(&tables[i]);
        let lower = v
            .levels
            .get(level + 1)
            .map(|l| overlapping(l, range.smallest, range.query_end()))
            .unwrap_or_default();
        return Some(Pick {
            level,
            upper,
            lower,
        });
    }
    None
}

/// The drop rule (see the module docs), fed one user key's versions at a
/// time, newest first. Shared by compaction and flush (slice 022) so the
/// two cannot drift apart.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DropRule {
    /// The oldest seq any reader can read at.
    oldest: Seq,
    /// Tombstones at or below `oldest` hide nothing below the output.
    bottom: bool,
    /// Whether the current key's newest version at or below `oldest` has
    /// been seen.
    seen_old: bool,
}

impl DropRule {
    /// The rule at `oldest`; `bottom` as [`Job::bottom`]. A flush passes
    /// `false`: older data may sit below L0.
    pub(crate) fn new(oldest: Seq, bottom: bool) -> DropRule {
        DropRule {
            oldest,
            bottom,
            seen_old: false,
        }
    }

    /// The next version is of a new user key.
    pub(crate) fn next_key(&mut self) {
        self.seen_old = false;
    }

    /// Whether to keep the current key's next version (newest first).
    pub(crate) fn keep(&mut self, seq: Seq, kind: Kind) -> bool {
        if seq > self.oldest {
            true
        } else if !self.seen_old {
            self.seen_old = true;
            !(kind == Kind::Tombstone && self.bottom)
        } else {
            false
        }
    }
}

/// A table builder's charge to the background share (slice 040): what
/// `Table2Builder` buffers (its open group, the large region, the filter
/// hashes and the index entries), released when the builder finishes or
/// is dropped (decision "G3 scope": the large region is buffered and
/// charged to the background share).
#[derive(Debug)]
struct Background(Charge);

impl BuildCharge for Background {
    fn set(&mut self, bytes: u64) {
        self.0.set(bytes);
    }
}

/// A table v2 being written (slice 040): a flush's or a compaction
/// output's. Its identity is the file number, the store's uuid and shard,
/// and the table's own `Fs::nonce` draw, taken when the table is created
/// (slice 039); its pages stream to the file through a `FileSink`, and what
/// the builder buffers is charged to the background share.
#[derive(Debug)]
pub(crate) struct Output {
    builder: Table2Builder<FileSink>,
    id: ObjectIdentity,
    /// Distinct user keys added.
    keys: u64,
}

impl Output {
    /// Creates table `number` in `dir` (the file must not exist).
    pub(crate) fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        origin: &Identity,
        opts: Table2Options,
        ledger: &Arc<Ledger>,
    ) -> Result<Output> {
        let id = ObjectIdentity {
            store_uuid: origin.store_uuid,
            origin_shard: origin.origin_shard,
            object_id: number,
            nonce: fs.nonce(),
        };
        let sink = FileSink::create(fs, &table_path(dir, number))?;
        let charge = Background(Charge::new(ledger, budget::Kind::Background, 0));
        let builder = Table2Builder::new(sink, opts, id)?.charged(Box::new(charge));
        Ok(Output {
            builder,
            id,
            keys: 0,
        })
    }

    /// Appends one entry, in internal order; `new_key` says it is the
    /// first of its user key in this table.
    #[inline]
    pub(crate) fn add(
        &mut self,
        key: &[u8],
        seq: Seq,
        kind: Kind,
        value: &[u8],
        new_key: bool,
    ) -> Result<()> {
        self.builder.add(key, seq, kind, value)?;
        self.keys += u64::from(new_key);
        Ok(())
    }

    /// Distinct user keys added.
    pub(crate) fn keys(&self) -> u64 {
        self.keys
    }

    /// Slice 049d: the table's range tombstones (canonical; an empty list
    /// means none), written as its section at `finish`.
    pub(crate) fn range_dels(&mut self, frags: Arc<FragList>) -> Result<()> {
        self.builder.range_dels(frags)
    }

    /// Writes the large region, filter, index and footer, syncs the file
    /// (not its directory entry: the caller's `sync_dir`) and closes it.
    /// Returns the table's manifest record: its size in whole pages, its
    /// key range, seqs and entries from the footer, its nonce and origin.
    pub(crate) fn finish(self) -> Result<TableMeta> {
        let Output { builder, id, .. } = self;
        Output::record(id, builder.finish()?)
    }

    /// The builder keeps no key hash (slice 040 review, change 2): the
    /// output is finished by [`Output::finish_with_key_hashes`] (a flush,
    /// from its memtable). Before the first `add`.
    pub(crate) fn without_hashes(mut self) -> Output {
        self.builder = self.builder.without_hashes();
        self
    }

    /// As [`Output::finish`], building the filter from the distinct keys'
    /// `key_hash`es `key_hashes` gives (`Memtable::for_each_key_hash`).
    pub(crate) fn finish_with_key_hashes(
        self,
        key_hashes: impl FnOnce(&mut dyn FnMut(u64)),
    ) -> Result<TableMeta> {
        let Output { builder, id, .. } = self;
        Output::record(id, builder.finish_with_key_hashes(key_hashes)?)
    }

    /// The manifest record of the finished table. Slice 049d (design 05
    /// §2.4, §6.4): a table with a section is recorded by tag 8, with its
    /// extended bounds (`table2::extended_bounds`), its `rd_*` values from
    /// the footer and `rd_covered = 0` (049f computes it); one without, by
    /// tag 7 with its point bounds, as before.
    fn record(id: ObjectIdentity, (sink, meta): (FileSink, Table2Meta)) -> Result<TableMeta> {
        drop(sink);
        let Table2Meta {
            pages,
            footer: f,
            range_dels,
            ..
        } = meta;
        let (smallest, largest, rd) = match (&f.rd, range_dels.as_deref()) {
            (Some(frd), Some(list)) if !list.is_empty() => {
                let (smallest, largest, bound_flags) = if planted(Canary::BoundsIgnoreFragments) {
                    (f.smallest.clone(), f.largest.clone(), 0)
                } else {
                    table2::extended_bounds(&f, Some(list))
                };
                let rd = TableRd {
                    bound_flags,
                    fragments: frd.fragments,
                    min_seq: frd.min_seq,
                    max_seq: frd.max_seq,
                    covered: 0,
                };
                (smallest, largest, Some(rd))
            }
            _ => (f.smallest.clone(), f.largest.clone(), None),
        };
        Ok(TableMeta {
            number: id.object_id,
            size: u64::from(pages) * PAGE_SIZE as u64,
            smallest,
            largest,
            min_seq: f.min_seq,
            max_seq: f.max_seq,
            entries: f.entries,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
            rd,
        })
    }
}

/// What a compaction's merge needs besides its inputs.
#[derive(Debug)]
pub(crate) struct Job<'a> {
    pub fs: &'a Arc<dyn Fs>,
    pub dir: &'a Path,
    /// The table v2 writer numbers (slice 040).
    pub table_opts: Table2Options,
    /// The store's identity: every output's origin (slice 039).
    pub identity: Identity,
    /// Cut outputs once they reach about this many bytes.
    pub table_bytes: u64,
    /// The oldest seq a reader can read at.
    pub oldest: Seq,
    /// No level below the output holds data, so tombstones at or below
    /// `oldest` hide nothing and are dropped.
    pub bottom: bool,
    /// The store's table cache: each output's builder charges its buffers
    /// to its ledger's background share (slice 028; slice 040: everything a
    /// table v2 builder buffers, the large region included).
    pub tables: &'a Arc<TableCache>,
    /// Slice 046: the inputs' read size in pages (`P_c`, at most
    /// `READAHEAD_PAGES`), the I/O controller's when the job started.
    pub read_pages: u64,
    /// Slice 049d (design 05 §6.4): the section cap of an output,
    /// `Options::table_range_del_bytes`, in stream bytes.
    pub table_range_del_bytes: u64,
    /// Review 1, L2: the output builder's reserve, one compaction's term of
    /// the background reserve (`budget::reserve_terms`): the carry is
    /// admitted only if the share also has this much free for the builder.
    pub builder_reserve: u64,
}

/// What [`run`] did (slice 049d, decision 3).
#[derive(Debug)]
pub(crate) enum Ran {
    /// The outputs' manifest records, in key order; empty if every entry
    /// was dropped and no fragment was carried.
    Outputs(Vec<TableMeta>),
    /// The carry's merged fragments did not fit the background share (or
    /// `merge` returned `TooLarge`): the job ended before it created any
    /// output. The message names the totals.
    Refused(String),
}

/// Merges the inputs of `pick` and writes the outputs (table v2, slice
/// 040), each synced (the directory is not). Output numbers come from the
/// store's shared counter `next_file`; this runs under no engine lock
/// (slice 018). Returns the outputs' manifest records in key order, each
/// with its nonce (slice 039: one `Fs::nonce` draw per output, taken when
/// the output is created); empty if every entry was dropped and no
/// fragment is carried.
///
/// Slice 049d: the inputs' range tombstones are carried ([`gather`]):
/// merged, pruned against `oldest` and made canonical, then clipped at the
/// output cuts ([`Sections`]). No version is dropped for being covered
/// (049e). If the carry does not fit the background share the job ends
/// before it creates any output: [`Ran::Refused`] (decision 3).
///
/// On `Err` some outputs may exist on disk; no manifest references them,
/// so the next open deletes them.
pub(crate) fn run(job: &Job<'_>, pick: &Pick, next_file: &AtomicU64) -> Result<Ran> {
    // The carry first: a refusal must come before any output exists.
    let carry = match gather(job, pick)? {
        Ok(c) => c,
        Err(why) => return Ok(Ran::Refused(why)),
    };
    // Slice 040: the inputs are read straight from their files (read
    // ahead, every group verified when reached), never through the block
    // cache: a compaction reads each page once, and its inputs are about
    // to be deleted.
    //
    // L0's upper inputs overlap, so each is its own source. A deeper
    // level's are sorted and disjoint, so they share one level source,
    // which opens one table at a time: a whole-level pick (slice 023) then
    // holds one table iterator per level, as a triggered pick does, not
    // one per input table.
    //
    // Inputs are loaded through the table cache as they are reached
    // (slice 029): every L0 table is loaded already.
    let mut set = ReadSet::compaction(job.read_pages);
    if pick.level == 0 {
        for t in &pick.upper {
            set.table(t)?;
        }
    } else {
        set.level(&pick.upper);
    }
    if !pick.lower.is_empty() {
        set.level(&pick.lower);
    }
    let mut it = MergingIter::new(set.sources(std::iter::empty()), None)?;

    let mut w = Writer {
        job,
        next_file,
        outputs: Vec::new(),
        out: None,
        sections: carry.map(|c| Sections::new(c, job.table_range_del_bytes)),
    };
    // The current user key, in a buffer reused from key to key: the merge
    // lends each entry, and only kept ones are copied (into the output).
    let mut cur_key: Vec<u8> = Vec::new();
    let mut started = false;
    // Whether the current user key has no version in `out` yet.
    let mut new_key = true;
    let mut rule = DropRule::new(job.oldest, job.bottom);
    let key_limit = budget::output_key_limit(job.table_bytes);
    while let Some(wi) = it.current() {
        let s = it.source(wi);
        let (key, seq, kind, value) = (s.key(), s.seq(), s.kind(), s.value());
        if !started || cur_key.as_slice() != key {
            // A user-key boundary: the only place an output with entries
            // may be cut. The section cap first (it may cut before `key`),
            // then the size rule, which counts the pending section bytes.
            let last = started.then_some(cur_key.as_slice());
            let pending = w.section_cap(last, Some(key))?;
            if w.out.as_ref().is_some_and(|(b, size)| {
                size.saturating_add(pending) >= job.table_bytes || b.keys() >= key_limit
            }) {
                w.cut(Some(key))?;
            }
            cur_key.clear();
            cur_key.extend_from_slice(key);
            started = true;
            new_key = true;
            rule.next_key();
        }
        if rule.keep(seq, kind) {
            let (b, size) = w.open()?;
            if b.keys() == 0 && *size == 0 {
                new_key = true;
            }
            b.add(key, seq, kind, value, new_key)?;
            new_key = false;
            *size = size
                .saturating_add(key.len() as u64)
                .saturating_add(value.len() as u64)
                .saturating_add(ENTRY_OVERHEAD);
        }
        it.advance()?;
    }
    let last = started.then_some(cur_key.as_slice());
    w.section_cap(last, None)?;
    w.cut(None)?;
    Ok(Ran::Outputs(w.outputs))
}

/// The outputs of one [`run`] as they are written.
struct Writer<'j, 'a> {
    job: &'j Job<'a>,
    next_file: &'j AtomicU64,
    outputs: Vec<TableMeta>,
    /// The output being written and its estimated entry bytes.
    out: Option<(Output, u64)>,
    /// The carried fragments, if any input had some.
    sections: Option<Sections>,
}

impl Writer<'_, '_> {
    /// The open output, created if there is none.
    fn open(&mut self) -> Result<&mut (Output, u64)> {
        if self.out.is_none() {
            let b = self.create()?;
            self.out = Some((b, 0));
        }
        match self.out.as_mut() {
            Some(o) => Ok(o),
            None => Err(Error::corruption("compaction: no open output")),
        }
    }

    fn create(&self) -> Result<Output> {
        let n = alloc_shared(self.next_file)?;
        Output::create(
            self.job.fs,
            self.job.dir,
            n,
            &self.job.identity,
            self.job.table_opts,
            self.job.tables.ledger(),
        )
    }

    /// Ends the open output at `c` (the first key of the next output;
    /// `None`: the last output): its section is the carried fragments in
    /// `[lo, c)`. An output with entries is finished whatever its
    /// section; one with no entries only if its section is not empty
    /// (an entry-free table); none is written with neither.
    fn cut(&mut self, c: Option<&[u8]>) -> Result<()> {
        let piece = match self.sections.as_mut() {
            Some(sec) => sec.take(c),
            None => None,
        };
        let out = self.out.take();
        let mut b = match (out, &piece) {
            (Some((b, _)), _) => b,
            (None, Some(_)) => self.create()?,
            (None, None) => return Ok(()),
        };
        if let Some(p) = piece
            && !planted(Canary::CarryDropsFragments)
        {
            b.range_dels(p)?;
        }
        self.outputs.push(b.finish()?);
        Ok(())
    }

    /// The section cap at a user-key boundary (design 05 §6.4): `last` is
    /// the user key the open output (if any) holds last, `next` the key
    /// about to be read (`None`: the merge's end). While the fragments
    /// pending for the open output up to just past `next` pass the cap
    /// with more than one piece, the output is cut at the largest point in
    /// `(last, next]` (just past `last`, a fragment start, or `next`) that
    /// keeps its section within the cap, or at the next fragment start if
    /// none does (one fragment over the cap alone, written whole). Returns
    /// the pending section bytes then, for the size rule.
    ///
    /// Review 1, H1: every iteration advances the open output's lower
    /// bound strictly (a cut at a key above it, at most `next`; or the
    /// last cut, open above, at the merge's end) or returns an error. The
    /// candidates lie in a finite set above that bound, so the loop ends.
    fn section_cap(&mut self, last: Option<&[u8]>, next: Option<&[u8]>) -> Result<u64> {
        loop {
            let Some(sec) = self.sections.as_mut() else {
                return Ok(0);
            };
            // `last` belongs to the open output only while it is open.
            let last = if self.out.is_some() { last } else { None };
            let succ_next = next.map(succ);
            let (bytes, pieces) = sec.peek(succ_next.as_deref());
            if bytes <= sec.cap || pieces <= 1 {
                sec.commit(succ_next.as_deref());
                return Ok(bytes);
            }
            let c = sec.choose(last, next);
            let advances = match (c.as_deref(), sec.lo.as_deref(), next) {
                // The last cut, open above, only at the merge's end.
                (None, _, None) => true,
                (None, _, Some(_)) => false,
                (Some(c), lo, next) => {
                    lo.is_none_or(|lo| c > lo)
                        && last.is_none_or(|l| c > l)
                        && next.is_none_or(|x| c <= x)
                }
            };
            if !advances {
                return Err(Error::corruption(format!(
                    "compaction: the range tombstone section cap made no progress: cut {:?} \
                     with the output open at {:?}, its last key {:?}, the next key {:?}",
                    c, sec.lo, last, next
                )));
            }
            self.cut(c.as_deref())?;
        }
    }
}

/// The successor of `k` in key order: `k` followed by a zero byte.
fn succ(k: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(k.len() + 1);
    v.extend_from_slice(k);
    v.push(0);
    v
}

/// LEB128 length of `v`.
fn varint_len(mut v: u64) -> u64 {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// A fragment's record bytes in the section stream (design 05 §2.2):
/// three varints, its bounds and its sequences.
fn record_bytes(start: &[u8], end: Option<&[u8]>, seqs: usize) -> u64 {
    let el = end.map_or(0, <[u8]>::len) as u64;
    varint_len(start.len() as u64)
        + varint_len(el)
        + varint_len(seqs as u64)
        + start.len() as u64
        + el
        + 8 * seqs as u64
}

/// Slice 049d: a list's section stream bytes, what
/// `table_range_del_bytes` caps.
pub(crate) fn section_bytes(l: &FragList) -> u64 {
    (0..l.len())
        .map(|i| record_bytes(l.start(i), l.end(i), l.seqs(i).len()))
        .sum()
}

/// The carry's merged fragments and the charge that holds them and room
/// for the largest piece an output can clip from them (review 1, L2:
/// admitted up front, beside the output builder's reserve, by [`gather`];
/// every piece is built within it; fix 4: [`CarryCharge`]).
#[derive(Debug)]
struct Carry {
    list: Arc<FragList>,
    /// Held until the job ends.
    _charge: CarryCharge,
}

/// The carry's charge (ruling on review 1's fix round, decision 1; fix 4):
/// the background share first, up to its limit less the output builder's
/// reserve, so the reserve stays free; the rest borrowed from the
/// metadata share's unused bytes, as `Ledger::memtables_headroom` lets
/// the memtables borrow them. The borrow is a metadata charge, so the
/// table cache (which keeps the share within its limit) and
/// `memtables_headroom` both see it, and it is admitted only within what
/// the memtables have not borrowed already: no byte is lent twice, no
/// share passes its limit, and the live bytes stay within the budget.
/// Fix 4 ruling: the borrow is at most one background share
/// ([`CarryCharge::borrow_cap`]). Both parts are [`Charge`]s, so the whole
/// charge is released when the job ends, whether it wrote its outputs,
/// was refused or failed.
#[derive(Debug)]
struct CarryCharge {
    ledger: Arc<Ledger>,
    bg: Charge,
    bg_bytes: u64,
    meta: Charge,
    meta_bytes: u64,
    /// The most the background share may hold with the carry's part in
    /// it: its limit less the builder's reserve.
    bg_limit: u64,
}

impl CarryCharge {
    fn new(ledger: &Arc<Ledger>, builder_reserve: u64) -> CarryCharge {
        CarryCharge {
            ledger: Arc::clone(ledger),
            bg: Charge::new(ledger, budget::Kind::Background, 0),
            bg_bytes: 0,
            meta: Charge::new(ledger, budget::Kind::Metadata, 0),
            meta_bytes: 0,
            bg_limit: ledger.limits.background.saturating_sub(builder_reserve),
        }
    }

    fn bytes(&self) -> u64 {
        self.bg_bytes.saturating_add(self.meta_bytes)
    }

    /// Fix 4 ruling: the most the carry borrows from the metadata share,
    /// one background share. Per carry, which is the whole borrow: one
    /// compaction runs at a time (`Core`'s `compacting`). With it a default store carries about
    /// 2 × 14 MiB of fragments, and decision 3's refusal fixtures
    /// (`rdel_e2e_carry`'s, about 36 MB merged) are still refused.
    fn borrow_cap(&self) -> u64 {
        self.ledger.limits.background
    }

    /// The most the metadata share's counter may hold with the borrow in
    /// it: its limit less what the memtables borrowed from it already
    /// (their bytes over their own share, `Ledger::memtables_headroom`).
    fn meta_limit(&self) -> u64 {
        let (memtables, _, _) = self.ledger.live();
        let lent = memtables.saturating_sub(self.ledger.limits.memtables);
        self.ledger.limits.metadata.saturating_sub(lent)
    }

    /// Grows the charge to `total` only if it fits: what the background
    /// share has free (beside the builder's reserve), then what the
    /// metadata share has unused, within [`CarryCharge::borrow_cap`]. If
    /// not, nothing changed. A charge at or above `total` is set to it.
    fn try_grow(&mut self, total: u64) -> bool {
        let cur = self.bytes();
        if total <= cur {
            self.set(total);
            return true;
        }
        let nothing_pending = AtomicU64::new(0);
        let extra = total - cur;
        let (_, bg_live, _) = self.ledger.live();
        let mut to_bg = extra.min(self.bg_limit.saturating_sub(bg_live));
        if to_bg > 0
            && !self
                .bg
                .try_grow(self.bg_bytes + to_bg, self.bg_limit, &nothing_pending)
        {
            // Lost a race for the room: borrow it all.
            to_bg = 0;
        }
        let to_meta = extra - to_bg;
        if to_meta > 0
            && (self.meta_bytes.saturating_add(to_meta) > self.borrow_cap()
                || !self.meta.try_grow(
                    self.meta_bytes + to_meta,
                    self.meta_limit(),
                    &nothing_pending,
                ))
        {
            // Nothing changed: the background part goes back.
            self.bg.set(self.bg_bytes);
            return false;
        }
        self.bg_bytes += to_bg;
        self.meta_bytes += to_meta;
        true
    }

    /// Makes the charge `total`, so it counts exactly the bytes held: a
    /// shrink returns the borrow first; a growth (none is expected past
    /// what `try_grow` admitted, as a list's bytes are within its
    /// estimate) is charged to the background share, as `Charge::set`
    /// would.
    fn set(&mut self, total: u64) {
        let cur = self.bytes();
        if total <= cur {
            let less = cur - total;
            let from_meta = less.min(self.meta_bytes);
            self.meta_bytes -= from_meta;
            self.bg_bytes -= less - from_meta;
        } else {
            self.bg_bytes += total - cur;
        }
        self.meta.set(self.meta_bytes);
        self.bg.set(self.bg_bytes);
    }
}

/// Review 1, L2: the most any piece `clip(list, lo, c)` takes, with its
/// fence: every fragment, every sequence and every key byte of `list`,
/// plus two bounds of at most `MAX_KEY_LEN` (a piece's clipped start and
/// end are `lo` and `c`, each a user key or a key's successor within
/// `MAX_KEY_LEN`).
fn piece_bound(list: &FragList) -> u64 {
    with_fence(FragList::column_bytes(
        list.len() as u64,
        list.seq_count(),
        list.key_bytes().saturating_add(2 * MAX_KEY_LEN as u64),
    ))
}

/// Whether `prune(l, oldest, |_, _| false)` would change `l`: some
/// fragment holds two sequences at or below `oldest`.
fn needs_prune(l: &FragList, oldest: Seq) -> bool {
    (0..l.len()).any(|i| {
        let q = l.seqs(i);
        q.len() - q.partition_point(|&s| s > oldest) >= 2
    })
}

/// [`FragList::column_bytes`] of `l`'s totals: what a copy of it, or a
/// list derived from it by `prune`, `clip` or `canonical`, takes at most
/// in columns.
fn columns_of(l: &FragList) -> u64 {
    FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes())
}

/// A fence's allowance on top of a list's columns (`merge` builds one
/// above 16 fragments; it is a fraction of the columns).
fn with_fence(cols: u64) -> u64 {
    cols.saturating_add(cols / 8)
}

/// The carry (design 05 §6.2 step 1, §6.3 without the drop; slice 049d
/// §1 steps 1 and 2): every input's list, pruned against `oldest` (with no
/// floor dropped: every reader reads at `S >= oldest`), merged, pruned
/// again and made canonical. Each list is charged to the background share
/// before it is built; `merge` takes the charge as its limit. `Ok(Err)` is
/// decision 3's refusal, before any output: a charge that does not fit, or
/// `merge`'s `TooLarge`. `Ok(Ok(None)`: no input has fragments.
fn gather(job: &Job<'_>, pick: &Pick) -> Result<std::result::Result<Option<Carry>, String>> {
    let mut lists: Vec<Arc<FragList>> = Vec::new();
    for t in pick.upper.iter().chain(&pick.lower) {
        if let Some(l) = t.range_dels()?
            && !l.is_empty()
        {
            lists.push(l);
        }
    }
    if lists.is_empty() {
        return Ok(Ok(None));
    }
    let ledger = job.tables.ledger();
    let limit = ledger.limits.background;
    let meta_limit = ledger.limits.metadata;
    let builder = job.builder_reserve;
    let mut charge = CarryCharge::new(ledger, builder);
    let mut held = 0u64;
    let refuse = |what: &str, bytes: u64| {
        Err(format!(
            "the compaction's range tombstone carry needs {bytes} B for {what}, more than the \
             background share ({limit} B, less the output builder's reserve of {builder} B) has \
             free with the metadata share's unused bytes ({meta_limit} B share); the job ends \
             before any output (049e replaces this refusal)"
        ))
    };
    // 1. Each input pruned against `oldest`.
    let oldest = job.oldest;
    let mut inputs: Vec<Arc<FragList>> = Vec::with_capacity(lists.len());
    for l in lists {
        if !needs_prune(&l, oldest) {
            inputs.push(l);
            continue;
        }
        let est = columns_of(&l);
        if !charge.try_grow(held.saturating_add(est)) {
            return Ok(refuse("an input's pruned list", est));
        }
        let p = range_del::prune(&l, oldest, |_, _| false);
        held = held.saturating_add(p.memory_bytes());
        charge.set(held);
        inputs.push(Arc::new(p));
    }
    // 2. The merge, charged at its totals before it allocates.
    let refs: Vec<&FragList> = inputs.iter().map(|a| &**a).collect();
    let t = range_del::merged_totals(&refs);
    let cols = FragList::column_bytes(t.frags as u64, t.seqs as u64, t.key_bytes as u64);
    let want = with_fence(cols);
    let totals = format!(
        "the merge of {} lists ({} fragments, {} sequences, {} key bytes)",
        refs.len(),
        t.frags,
        t.seqs,
        t.key_bytes
    );
    if !t.fits() || !charge.try_grow(held.saturating_add(want)) {
        return Ok(refuse(&totals, want));
    }
    let merged = match range_del::merge(&refs, want) {
        Ok(m) => m,
        Err(FragError::TooLarge) => return Ok(refuse(&totals, want)),
        Err(e) => {
            return Err(Error::corruption(format!(
                "compaction: the inputs' range tombstones do not merge: {e}"
            )));
        }
    };
    drop(refs);
    drop(inputs);
    held = merged.memory_bytes();
    charge.set(held);
    // 3. Pruned again (the union of the inputs' lists can hold several
    //    sequences at or below `oldest`), then canonical.
    let merged = if needs_prune(&merged, oldest) {
        let est = columns_of(&merged);
        if !charge.try_grow(held.saturating_add(est)) {
            return Ok(refuse("the merge's pruned list", est));
        }
        let p = range_del::prune(&merged, oldest, |_, _| false);
        drop(merged);
        held = p.memory_bytes();
        charge.set(held);
        p
    } else {
        merged
    };
    let fin = if merged.is_canonical() {
        merged
    } else {
        let est = columns_of(&merged);
        if !charge.try_grow(held.saturating_add(est)) {
            return Ok(refuse("the merge's canonical list", est));
        }
        let c = range_del::canonical(&merged);
        drop(merged);
        held = c.memory_bytes();
        charge.set(held);
        c
    };
    if fin.is_empty() {
        return Ok(Ok(None));
    }
    // 4. Review 1, L2: admitted up front, before any output exists: the
    //    list held and room for its largest clip piece, beside the output
    //    builder's reserve (`Output::create`'s charge, one compaction's
    //    term of the background reserve), which `CarryCharge` keeps free
    //    in the background share. The list and the piece room stay
    //    charged until the job ends; the builder charges its own buffers
    //    as it writes, within the room kept free. Ruling on review 1's fix
    //    round: what the background share lacks is borrowed from the
    //    metadata share's unused bytes.
    let piece = piece_bound(&fin);
    let need = held.saturating_add(piece);
    if !charge.try_grow(need) {
        return Ok(refuse(
            &format!("the carried list ({held} B) and its largest output piece ({piece} B)"),
            need,
        ));
    }
    Ok(Ok(Some(Carry {
        list: Arc::new(fin),
        _charge: charge,
    })))
}

/// The carried fragments' assignment to outputs (design 05 §6.4): output
/// `i` gets `clip(list, cut[i-1], cut[i])`, the first open below and the
/// last open above. The open output's pending section is measured as the
/// merge moves, from where it was (`b`, `sum`), not from its start.
#[derive(Debug)]
struct Sections {
    carry: Carry,
    cap: u64,
    /// The open output's lower bound (`None`: the first output).
    lo: Option<Vec<u8>>,
    /// The first fragment whose end is above `lo`.
    a: usize,
    /// The fragments in `[a, b)` end at or before the last committed
    /// position; their records (starts clipped at `lo`) sum to `sum`.
    b: usize,
    sum: u64,
}

impl Sections {
    fn new(carry: Carry, cap: u64) -> Sections {
        Sections {
            carry,
            cap,
            lo: None,
            a: 0,
            b: 0,
            sum: 0,
        }
    }

    fn list(&self) -> &FragList {
        &self.carry.list
    }

    /// Fragment `i`'s start clipped at `lo`.
    fn start(&self, i: usize) -> &[u8] {
        let s = self.list().start(i);
        match self.lo.as_deref() {
            Some(l) if l > s => l,
            _ => s,
        }
    }

    /// Whether fragment `i` ends at or before `x` (`None`: no bound).
    fn ends_by(&self, i: usize, x: Option<&[u8]>) -> bool {
        match (self.list().end(i), x) {
            (_, None) => true,
            (None, Some(_)) => false,
            (Some(e), Some(x)) => e <= x,
        }
    }

    /// Fragment `i`'s record clipped to `[lo, hi)`.
    fn rec(&self, i: usize, hi: Option<&[u8]>) -> u64 {
        let l = self.list();
        let end = match (l.end(i), hi) {
            (Some(e), Some(h)) => Some(if h < e { h } else { e }),
            (e, None) => e,
            (None, h) => h,
        };
        record_bytes(self.start(i), end, l.seqs(i).len())
    }

    /// From the state `(b, sum)`, the pending bytes and pieces of the
    /// open output if it ended at `x`, and the state advanced to `x`.
    /// Stops adding whole fragments once past the cap.
    ///
    /// Review 1, H1: only pieces that exist are counted. Fragment `b`
    /// (the first not added) has a piece below `x` only if it starts below
    /// `x`; it is then either cut by `x` (its clipped record counted) or,
    /// when the loop stopped at the cap, one more piece at least.
    fn measure(&self, mut b: usize, mut sum: u64, x: Option<&[u8]>) -> (u64, usize, usize, u64) {
        let n = self.list().len();
        while b < n && self.ends_by(b, x) && sum <= self.cap {
            sum = sum.saturating_add(self.rec(b, None));
            b += 1;
        }
        let mut bytes = sum;
        let mut pieces = b - self.a;
        if b < n && x.is_none_or(|x| self.list().start(b) < x) {
            if !self.ends_by(b, x) {
                bytes = bytes.saturating_add(self.rec(b, x));
            }
            pieces += 1;
        }
        (bytes, pieces, b, sum)
    }

    /// The pending bytes and pieces if the open output ended at `x`.
    fn peek(&self, x: Option<&[u8]>) -> (u64, usize) {
        let (bytes, pieces, _, _) = self.measure(self.b, self.sum, x);
        (bytes, pieces)
    }

    /// Advances the committed state to `x` (every later query is at or
    /// past it).
    fn commit(&mut self, x: Option<&[u8]>) {
        let (_, _, b, sum) = self.measure(self.b, self.sum, x);
        self.b = b;
        self.sum = sum;
    }

    /// The first fragment whose start is above `x`.
    fn first_start_above(&self, x: &[u8]) -> usize {
        match self.list().locate(x) {
            Ok(i) => i + 1,
            Err(i) => i,
        }
    }

    /// The cut for [`Writer::section_cap`]: the largest candidate in
    /// `(last, next]`, above `lo`, whose section stays within the cap, or
    /// the smallest candidate if none does. Candidates, ascending: just
    /// past `last` (if the output holds entries and the bound stays a
    /// valid key), each fragment start, then `next`.
    fn choose(&self, last: Option<&[u8]>, next: Option<&[u8]>) -> Option<Vec<u8>> {
        let floor: Option<&[u8]> = match (last, self.lo.as_deref()) {
            (Some(l), Some(lo)) => Some(if l > lo { l } else { lo }),
            (l, lo) => l.or(lo),
        };
        let mut cands: Vec<Vec<u8>> = Vec::new();
        if self.a >= self.list().len() {
            return next.map(<[u8]>::to_vec);
        }
        if let Some(l) = last
            && l.len() < MAX_KEY_LEN
        {
            cands.push(succ(l));
        }
        let n = self.list().len();
        let mut j = floor.map_or(
            // The first output with nothing before: every start above the
            // first fragment's.
            1,
            |f| self.first_start_above(f),
        );
        while j < n {
            let s = self.list().start(j);
            if next.is_some_and(|x| s >= x) {
                break;
            }
            if cands.last().is_none_or(|c| c.as_slice() < s) {
                cands.push(s.to_vec());
            }
            j += 1;
        }
        if let Some(x) = next
            && cands.last().is_none_or(|c| c.as_slice() < x)
        {
            cands.push(x.to_vec());
        }
        let (mut b, mut sum) = (self.b, self.sum);
        let mut best: Option<Vec<u8>> = None;
        for c in cands.iter() {
            let (bytes, _, nb, ns) = self.measure(b, sum, Some(c));
            if bytes > self.cap {
                break;
            }
            (b, sum) = (nb, ns);
            best = Some(c.clone());
        }
        // None fits: the first fragment pending is over the cap alone. Cut
        // at the first candidate past its end, so it is written whole in
        // one output, not split in two over-cap pieces; else the smallest.
        best.or_else(|| {
            let whole = match self.list().end(self.a) {
                Some(e) => cands.iter().position(|c| c.as_slice() >= e),
                None => None,
            };
            match whole {
                Some(i) => Some(cands.swap_remove(i)),
                None => cands.into_iter().next(),
            }
        })
    }

    /// The open output's section, ending at `c`, and the next output's
    /// start: `clip(list, lo, c)` (the `ClipDropsPiece` canary leaves out
    /// a piece that began before `lo`). Review 1, L2: built within the
    /// room [`gather`] admitted for the largest piece ([`piece_bound`]),
    /// which the carry's charge holds; nothing is charged here. Once the
    /// last output (open above) was cut, every later piece is empty.
    fn take(&mut self, c: Option<&[u8]>) -> Option<Arc<FragList>> {
        let list = Arc::clone(&self.carry.list);
        if self.a >= list.len() {
            // Every fragment ends at or below `lo`, or the last cut was
            // taken (`c` was `None`): nothing is left.
            return None;
        }
        let lo = match self.lo.as_deref() {
            Some(l) if planted(Canary::ClipDropsPiece) => {
                let j = match list.locate(l) {
                    Ok(i) if list.start(i) < l => i + 1,
                    Ok(i) | Err(i) => i,
                };
                Some(if j < list.len() {
                    list.start(j).to_vec()
                } else {
                    l.to_vec()
                })
            }
            l => l.map(<[u8]>::to_vec),
        };
        let piece = range_del::clip(&list, lo.as_deref(), c);
        // The next output starts at `c`.
        if let Some(c) = c {
            self.lo = Some(c.to_vec());
            self.a = match list.locate(c) {
                Ok(i) | Err(i) => i,
            };
        } else {
            self.a = list.len();
        }
        self.b = self.a;
        self.sum = 0;
        (!piece.is_empty()).then(|| Arc::new(piece))
    }
}

#[cfg(test)]
mod carry_charge_tests {
    //! Fix 4: the carry's charge borrows the metadata share's unused bytes
    //! (added by the implementer).
    use super::*;
    use crate::budget::Limits;

    const MB: u64 = 1 << 20;

    fn ledger() -> Arc<Ledger> {
        Arc::new(Ledger::new(Limits {
            budget: 100 * MB,
            memtables: 20 * MB,
            block_cache: 40 * MB,
            background: 10 * MB,
            metadata: 30 * MB,
        }))
    }

    /// (background live, metadata live).
    fn live(l: &Ledger) -> (u64, u64) {
        let (_, bg, meta) = l.live();
        (bg, meta)
    }

    #[test]
    fn background_first_then_borrow_keeps_builder_reserve_free() {
        let l = ledger();
        let mut c = CarryCharge::new(&l, 2 * MB);
        assert!(c.try_grow(5 * MB));
        assert_eq!(live(&l), (5 * MB, 0));
        // 8 MiB of background (10 less the 2 MiB reserve), 4 borrowed.
        assert!(c.try_grow(12 * MB));
        assert_eq!(live(&l), (8 * MB, 4 * MB));
        // A shrink returns the borrow first.
        c.try_grow(9 * MB);
        assert_eq!(live(&l), (8 * MB, MB));
        c.try_grow(3 * MB);
        assert_eq!(live(&l), (3 * MB, 0));
        drop(c);
        assert_eq!(live(&l), (0, 0));
    }

    #[test]
    fn borrow_capped_at_one_background_share_refusal_changes_nothing() {
        let l = ledger();
        let mut c = CarryCharge::new(&l, 2 * MB);
        // 8 MiB of background + the 10 MiB cap.
        assert!(c.try_grow(18 * MB));
        assert_eq!(live(&l), (8 * MB, 10 * MB));
        assert!(!c.try_grow(18 * MB + 1));
        assert_eq!(live(&l), (8 * MB, 10 * MB));
        drop(c);
        assert_eq!(live(&l), (0, 0));
        // From empty: the background part goes back on a refusal.
        let mut d = CarryCharge::new(&l, 2 * MB);
        assert!(!d.try_grow(18 * MB + 1));
        assert_eq!(live(&l), (0, 0));
    }

    #[test]
    fn borrow_sees_the_table_cache_and_the_memtables() {
        let l = ledger();
        // The table cache holds 25 MiB: 5 unused.
        let tc = Charge::new(&l, budget::Kind::Metadata, 25 * MB);
        let mut c = CarryCharge::new(&l, 2 * MB);
        assert!(!c.try_grow(8 * MB + 5 * MB + 1));
        assert_eq!(live(&l), (0, 25 * MB));
        assert!(c.try_grow(8 * MB + 5 * MB));
        assert_eq!(live(&l), (8 * MB, 30 * MB));
        // `memtables_headroom` sees the borrow: nothing left to lend.
        assert_eq!(l.memtables_headroom(), 20 * MB);
        c.try_grow(0);
        drop(tc);
        // The memtables borrowed 3 MiB of the metadata share already.
        l.charge_memtable(23 * MB);
        assert!(!c.try_grow(8 * MB + 27 * MB + 1));
        assert!(!c.try_grow(8 * MB + 10 * MB + 1));
        let mut tight = Charge::new(&l, budget::Kind::Metadata, 20 * MB);
        assert!(!c.try_grow(8 * MB + 7 * MB + 1));
        assert!(c.try_grow(8 * MB + 7 * MB));
        assert_eq!(live(&l), (8 * MB, 27 * MB));
        tight.set(0);
        l.release_memtable(23 * MB);
        drop(c);
        assert_eq!(live(&l), (0, 0));
    }
}
