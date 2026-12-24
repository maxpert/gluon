//! Leveled compaction: what to compact, and the merge that writes the outputs.
//!
//! This module picks inputs and writes output tables; it touches no
//! manifest and deletes nothing. The engine (`db.rs`) commits the result:
//! it syncs the directory, appends one manifest edit that adds the outputs
//! and removes the inputs, installs the new version, and only then deletes
//! the inputs. The merge runs under no engine lock, on a worker thread or the
//! caller's; only the edit and the install take the state lock.
//!
//! # Picking
//!
//! - L0 → L1 when L0 holds `l0_compaction_trigger` tables (or on
//!   `Db::compact` whenever L0 is non-empty). Every L0 table is an input:
//!   L0 tables overlap, and an older one left behind could hold a version
//!   that a newer one being pushed down shadows. Where that merge is refused
//!   for its range tombstones, `Db::compact` and `Db::compact_all` take the
//!   oldest tables only ([`pick_l0_oldest`]): the ones left are newer.
//! - Ln → Ln+1 (n ≥ 1) when level n's bytes exceed
//!   `level_base_bytes × level_multiplier^(n-1)`. One table of level n is
//!   picked round-robin by key (a per-level pointer), plus every table of
//!   level n+1 that overlaps the inputs' key range.
//! - The deepest level, [`MAX_LEVELS`]` - 1`, is never compacted further.
//! - A whole level (`Db::compact_all`): every table of level n and every table
//!   of level n+1, overlapping or not, into n+1. A full compaction runs one
//!   such pick per level, from L0 down to the deepest non-empty level, and on
//!   down while the level it reached is over its target.
//! - Every level at once (`Db::compact_all`, [`pick_whole`]): every table of
//!   the store into the deepest non-empty level, in place of the picks a level
//!   at a time that would end there, which write the upper levels' data again
//!   for each level.
//! - In place: one table of level n (at least 1), rewritten in level n, cut so
//!   that each part overlaps fewer tables of level n+1 ([`split_in_place`]),
//!   or to drop range tombstones at the bottom ([`pick_in_place`]). Only in a
//!   store where a compaction was refused for its range tombstones.
//!
//! A pick whose inputs include a table the store has isolated as corrupt is
//! refused ([`pick_triggered`] passes over it to the next candidate; the
//! engine refuses the others).
//!
//! # Moving
//!
//! A pick that overlaps nothing in the output level, and in which a rewrite
//! would clean up nothing, is not merged: the engine moves its tables one level
//! down with a manifest edit ([`moves`]). A triggered pick takes the tables
//! after it along, as far as the level is over its target ([`followers`]).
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
//! [`DropRule`] is the rule. A flush applies it too (`Core::build_l0`), always
//! with `bottom = false`.
//!
//! Compactions only: before the rule, a version a range tombstone at or below
//! `oldest` covers is dropped (the inputs' merged fragments `M`,
//! [`range_del::GcCursor`]); and a fragment's newest sequence at or below
//! `oldest` is dropped from the outputs when no table deeper than the output
//! level meets its range ([`range_del::Beneath`]). Sequences above `oldest`
//! always stay.
//!
//! # Zeroed sequences
//!
//! With `Options::lean_pages` ([`Job::lean`], Z0) and nothing below the
//! output ([`Job::bottom`], Z1), a kept version `(k, p, kind)` is written
//! with seq 0 when `p <= oldest` (Z2) and it is not a tombstone (Z3).
//! Every reader of the outputs reads at `S >= oldest >= p`, so `0` and `p`
//! answer alike. Z4, "no carried fragment covering `k` at or below
//! `oldest`", follows from the floor drop above: at the bottom nothing
//! lies beneath, so every such sequence is dropped from the outputs before
//! any is written (a refusal ends the job before any output). It is a
//! debug assertion. Footer and manifest `max_seq` stay the largest original
//! seq ([`Table2Builder::add_original`]).
//!
//! # Parts
//!
//! A merge of 32 MiB or more is split by key range into up to
//! `Options::compaction_threads` merges ([`parts`]), which run at the same time
//! and share the job's inputs. One manifest edit installs the outputs of all.
//!
//! # Outputs
//!
//! An output is cut once its estimated size reaches `table_bytes`, or once
//! it holds `budget::output_key_limit(table_bytes)` distinct keys (tiny
//! entries would otherwise pass the background reserve's filter hash term;
//! entries of 48 estimated bytes or more reach the size first), and only
//! between two user keys, so one key's versions never span two outputs of a
//! level. Outputs of one compaction are therefore sorted and non-overlapping.
//!
//! # Large values
//!
//! A value over 64 KiB is not read by the merge. The output takes its
//! length and `check` from the input's reference and keeps a
//! [`LargeInput`](crate::page::LargeInput), which holds the input's file
//! (not its `Table2`, so the table cache can still evict the metadata). [`Output::finish_attributed`]
//! then reads, checks and writes each value, at most 1 MiB at a time. So:
//!
//! - an output holds the files of only the inputs it took a large value
//!   from, until it is finished. Each is a slot of the table cache, open
//!   only within `max_open_files` and in use only during a read, so a
//!   compaction needs one descriptor at a time for them and the bound
//!   holds whatever the number of inputs;
//! - damage in a large value is found when its output is finished. The
//!   error still names the input ([`Ran::Corrupt`]). Damage in a value the
//!   compaction drops is not found.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod pack;
mod parts;

pub(crate) use pack::{Encode, TargetSize};
#[cfg(test)]
pub(crate) use parts::LAST_PARTS;
pub(crate) use parts::Split;

use crate::bounds::{self, Bounds, QueryEnd, handle_bounds};
use crate::budget::{self, Charge, Ledger};
use crate::coding;
use crate::db::{TableHandle, Version, alloc_shared};
use crate::error::{Error, Result};
use crate::fs::Fs;
use crate::iter::{Fault, MergingIter, ReadSet, Val};
use crate::key::{Kind, MAX_KEY_LEN, Seq};
use crate::manifest::{Identity, TableMeta, TableRd};
use crate::page::{
    BuildError, BuilderConfig, Canary, LargeSource, PAYLOAD_END, ValueLayout, planted,
};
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

/// The inputs of one compaction: tables of `level` and of `level + 1`, or of
/// every level from `level` to a deeper output level ([`pick_whole`]).
#[derive(Debug, Clone)]
pub(crate) struct Pick {
    /// The level the upper inputs come from; outputs go to `level + 1`, or
    /// one deeper for each level of `between`.
    pub level: usize,
    /// Inputs from `level`, newest first for L0.
    pub upper: Vec<Arc<TableHandle>>,
    /// The inputs of the levels between `level` and the output level, from
    /// the shallowest, each level sorted. None but in [`pick_whole`]'s pick.
    pub between: Vec<Vec<Arc<TableHandle>>>,
    /// Inputs from the output level that overlap the others, sorted.
    pub lower: Vec<Arc<TableHandle>>,
    /// Keys, ascending, at which an output must end ([`split_in_place`]); none
    /// for every other pick.
    pub cuts: Vec<Vec<u8>>,
}

impl Pick {
    /// The output level.
    pub(crate) fn output_level(&self) -> usize {
        self.level + 1 + self.between.len()
    }

    /// The inputs of each level, from `level` to the output level.
    pub(crate) fn levels(&self) -> impl Iterator<Item = (usize, &[Arc<TableHandle>])> {
        std::iter::once(&self.upper)
            .chain(&self.between)
            .chain(std::iter::once(&self.lower))
            .enumerate()
            .map(|(i, tables)| (self.level + i, tables.as_slice()))
    }

    /// Every input with its level, the shallowest level first.
    pub(crate) fn inputs(&self) -> impl Iterator<Item = (usize, &Arc<TableHandle>)> {
        self.levels()
            .flat_map(|(level, tables)| tables.iter().map(move |t| (level, t)))
    }

    /// Whether this is [`pick_whole`]'s pick.
    pub(crate) fn whole(&self) -> bool {
        !self.between.is_empty()
    }

    /// Whether the pick rewrites tables of `output_level` in place: it takes
    /// nothing from `level`.
    pub(crate) fn in_place(&self) -> bool {
        self.upper.is_empty()
    }
}

/// The hash of everything but the entries that shapes the bytes of an output
/// ([`FooterForm::id`](crate::table2::FooterForm)): two outputs of equal ids
/// and entries are cut and written alike. Never 0. A new writer option, or a
/// writer that packs better, must change it.
pub(crate) fn form_id(
    opts: &Table2Options,
    lean: bool,
    table_bytes: u64,
    encode: Option<&Encode>,
) -> u64 {
    // Every field is named, so that a new one does not compile until it is
    // decided here.
    let Table2Options {
        groups,
        filter_millibits_per_key,
    } = *opts;
    let BuilderConfig {
        inline_max,
        old_inline_max,
        tie_min_fill,
        small_value_max,
        run_cap_pages,
        lean_pages,
        value_layout,
    } = groups;
    let max_back = match value_layout {
        ValueLayout::Runs => 0,
        ValueLayout::Interleaved { max_back } => u64::from(max_back),
    };
    // The encode workers change no byte.
    let (dictionaries, min_value_bytes, target) = match encode {
        None => (0, 0, 0),
        Some(Encode {
            dictionaries,
            min_value_bytes,
            target: TargetSize::Raw(t) | TargetSize::Stored(t),
            pool: _,
        }) => (1 + u64::from(*dictionaries), *min_value_bytes as u64, *t),
    };
    let fields = [
        FORM_VERSION,
        inline_max as u64,
        old_inline_max as u64,
        u64::from(tie_min_fill),
        small_value_max as u64,
        run_cap_pages as u64,
        u64::from(lean_pages),
        max_back,
        u64::from(filter_millibits_per_key),
        u64::from(lean),
        table_bytes,
        dictionaries,
        min_value_bytes,
        target,
    ];
    let mut b = Vec::with_capacity(fields.len() * 8);
    for f in fields {
        b.extend_from_slice(&f.to_le_bytes());
    }
    coding::xxh3(&b, coding::SEED_FILE).max(1)
}

/// The writer's own version in [`form_id`]: raised when the same options and
/// entries give other bytes.
const FORM_VERSION: u64 = 1;

/// Whether the upper inputs of `pick` go to the output level as they are, with
/// a manifest edit and no rewrite: each one [`may_move`], and
///
/// - they come from L1 or deeper, so none overlaps another. (L0's tables
///   overlap in general, and are pinned in memory while their handle lives.)
/// - there is no lower input: they overlap nothing in the output level.
///   `Db::compact_all` picks every table of that level, so it moves only into
///   an empty one.
pub(crate) fn moves(job: &Job<'_>, pick: &Pick, settle: bool) -> bool {
    pick.level > 0
        && !pick.in_place()
        && !pick.whole()
        && pick.lower.is_empty()
        && pick.cuts.is_empty()
        && pick.upper.iter().all(|t| may_move(job, t, settle))
}

/// Whether a rewrite of `t`, which overlaps nothing in the output level, would
/// clean up nothing: a compaction wrote it with this job's options
/// ([`Job::form_id`]), and it holds one version per key and no range
/// tombstone. With nothing below the output it holds no point tombstone
/// either; above other data [`DropRule`] keeps one whatever the snapshots.
///
/// A table written above other data keeps its sequence numbers in the bottom
/// level then: they cost reads a little and change no answer. With `settle`
/// (`Db::compact_all`) that is not enough, and the bottom level takes only
/// tables in its own form ([`FooterForm::settled`](crate::table2::FooterForm)).
///
/// It reads the footer, so it may load the table. A table that does not load
/// is left to the merge, which reports it.
pub(crate) fn may_move(job: &Job<'_>, t: &Arc<TableHandle>, settle: bool) -> bool {
    t.meta.rd.is_none()
        && t.table().is_ok_and(|t| {
            let f = t.table().footer();
            f.form.id == job.form_id()
                && f.distinct_keys == f.entries
                && (!job.bottom || (f.tombstones == 0 && (f.form.settled || !settle)))
        })
}

/// The tables that the step of `pick`, one table of a level over its `target`,
/// may take along if it moves: those right after it in key order, until the
/// level is within its target. Each overlaps nothing in the output level and
/// is not `refused`. It reads no footer: [`may_move`] decides about each.
pub(crate) fn followers(
    v: &Version,
    pick: &Pick,
    target: u64,
    mut refused: impl FnMut(&Pick) -> bool,
) -> Vec<Arc<TableHandle>> {
    let mut out = Vec::new();
    let ([first], true) = (pick.upper.as_slice(), pick.lower.is_empty()) else {
        return out;
    };
    let tables = &v.levels[pick.level];
    let mut over = level_bytes(tables)
        .saturating_sub(target)
        .saturating_sub(first.meta.size);
    let after = tables
        .iter()
        .skip_while(|t| t.meta.number != first.meta.number)
        .skip(1);
    for t in after {
        if over == 0 {
            break;
        }
        let p = pick_table(v, pick.level, t);
        if !p.lower.is_empty() || refused(&p) {
            break;
        }
        over = over.saturating_sub(t.meta.size);
        out.push(Arc::clone(t));
    }
    out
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
    pick_l0_oldest(v, usize::MAX)
}

/// The `n` oldest L0 tables (all, if it holds fewer), and the L1 tables they
/// overlap; `None` if there are none.
///
/// The tables left in L0 are newer than every input, as those are that a flush
/// adds while a merge of all of L0 runs. So this needs no rule of its own: the
/// version it leaves is one that merge could have left too.
pub(crate) fn pick_l0_oldest(v: &Version, n: usize) -> Option<Pick> {
    let l0 = v.levels.first()?;
    let upper = l0[l0.len().saturating_sub(n)..].to_vec();
    let range = key_range(&upper)?;
    let lower = v
        .levels
        .get(1)
        .map(|l| overlapping(l, &range.smallest, range.query_end()))
        .unwrap_or_default();
    Some(Pick {
        level: 0,
        upper,
        between: Vec::new(),
        lower,
        cuts: Vec::new(),
    })
}

/// Every table of `level` and every table of `level + 1` (one step of
/// `Db::compact_all`); `None` if `level` is empty, or is the deepest level and
/// so has nowhere to go.
///
/// Every table of `level + 1` is an input, not only those the upper
/// inputs overlap, so the step rewrites the whole output level at once.
pub(crate) fn pick_level(v: &Version, level: usize) -> Option<Pick> {
    if level + 1 >= MAX_LEVELS {
        return None;
    }
    let upper = v.levels.get(level).filter(|l| !l.is_empty())?.clone();
    let lower = v.levels.get(level + 1).cloned().unwrap_or_default();
    Some(Pick {
        level,
        upper,
        between: Vec::new(),
        lower,
        cuts: Vec::new(),
    })
}

/// Every table of the store, into `deepest`, the deepest level that holds one
/// (`Db::compact_all`). `None` if that saves nothing: no table lies two levels
/// or more above it, so [`pick_level`] writes each entry once too. `None` also
/// if the merge would have more than `heads` sources, what the compaction's
/// reserve holds buffers for (`budget::merge_heads`): one per L0 table and one
/// per deeper level.
pub(crate) fn pick_whole(v: &Version, deepest: usize, heads: u64) -> Option<Pick> {
    let level = v.levels.iter().position(|l| !l.is_empty())?;
    if level + 1 >= deepest || deepest >= MAX_LEVELS {
        return None;
    }
    let pick = Pick {
        level,
        upper: v.levels[level].clone(),
        between: v.levels.get(level + 1..deepest)?.to_vec(),
        lower: v.levels.get(deepest)?.clone(),
        cuts: Vec::new(),
    };
    let sources = |(level, tables): (usize, &[Arc<TableHandle>])| match level {
        0 => tables.len() as u64,
        _ => u64::from(!tables.is_empty()),
    };
    (pick.levels().map(sources).sum::<u64>() <= heads).then_some(pick)
}

/// `table` of `level` (at least 1) and the tables of `level + 1` it overlaps.
pub(crate) fn pick_table(v: &Version, level: usize, table: &Arc<TableHandle>) -> Pick {
    let range = handle_bounds(table);
    let lower = v
        .levels
        .get(level + 1)
        .map(|l| overlapping(l, range.smallest, range.query_end()))
        .unwrap_or_default();
    Pick {
        level,
        upper: vec![Arc::clone(table)],
        between: Vec::new(),
        lower,
        cuts: Vec::new(),
    }
}

/// `table` of `level` (at least 1) rewritten in its own level. With nothing
/// below the level, that drops the range tombstones no reader needs.
pub(crate) fn pick_in_place(level: usize, table: &Arc<TableHandle>) -> Pick {
    Pick {
        level: level.saturating_sub(1),
        upper: Vec::new(),
        between: Vec::new(),
        lower: vec![Arc::clone(table)],
        cuts: Vec::new(),
    }
}

/// The one upper table of `pick` rewritten in its own level, cut into tables
/// that each overlap fewer of `pick.lower`: groups of about `most` range
/// tombstone fragments, at least two groups. `None` if there is one lower
/// table or none.
///
/// The upper table meets the first and the last lower table, and every cut
/// is the start of a lower table other than the first, so there is something
/// of it on both sides of each cut.
pub(crate) fn split_in_place(pick: &Pick, most: u64) -> Option<Pick> {
    let [table] = pick.upper.as_slice() else {
        return None;
    };
    if pick.level == 0 || pick.lower.len() < 2 {
        return None;
    }
    let mut cuts = Vec::new();
    let mut group = 0u64;
    for (i, t) in pick.lower.iter().enumerate() {
        let n = t.meta.rd.map_or(0, |rd| u64::from(rd.fragments));
        if i > 0 && group.saturating_add(n) > most {
            cuts.push(t.meta.smallest.clone());
            group = 0;
        }
        group = group.saturating_add(n);
    }
    if cuts.is_empty() {
        cuts.push(pick.lower[pick.lower.len() / 2].meta.smallest.clone());
    }
    Some(Pick {
        cuts,
        ..pick_in_place(pick.level, table)
    })
}

/// The tables whose move one level down can let `pick`, refused at the range
/// tombstone carry, fit later, in the order to try them.
///
/// - Its lower inputs that hold fragments: `pick` then meets fewer.
/// - For a pick of a whole level below L0 (`split`), its upper inputs
///   instead, those with fragments first: moved one at a time they do the
///   pick's work. L0's tables overlap, so none of them moves
///   ([`pick_l0_oldest`] merges some of them).
///
/// None when they are in the deepest level.
pub(crate) fn relief_picks<'a>(
    v: &'a Version,
    pick: &'a Pick,
    split: bool,
) -> impl Iterator<Item = Pick> + 'a {
    let split = split && pick.level > 0;
    let (level, tables) = if split {
        (pick.level, &pick.upper)
    } else {
        (pick.level + 1, &pick.lower)
    };
    let with = |rd: bool| tables.iter().filter(move |t| t.meta.rd.is_some() == rd);
    with(true)
        .chain(with(false).filter(move |_| split))
        .filter(move |_| level + 1 < MAX_LEVELS)
        .map(move |t| pick_table(v, level, t))
}

/// The range tombstone fragments of `pick`'s inputs, by their manifest
/// records.
pub(crate) fn fragments(pick: &Pick) -> u64 {
    pick.inputs()
        .filter_map(|(_, t)| t.meta.rd)
        .fold(0, |n, rd| n.saturating_add(u64::from(rd.fragments)))
}

/// The compaction a trigger asks for, if any: L0 by count first, then the
/// shallowest level over its target size. `pointers[n]` is the bounds of
/// the last table compacted out of level n (`None` if none was); the next
/// pick at that level is the first table its end is before, wrapping
/// around (`bounds::next_after`), and table 0 for a level never picked.
///
/// A candidate `refused` returns true for (its inputs include a table isolated
/// as corrupt) is passed over: L0's pick for the levels' picks, a level's
/// pointer table for the level's next table (wrapping), a level whose every
/// table is refused for the next level. Any one table of a level with the
/// tables of the next it overlaps is a valid compaction; the pointer only
/// spreads the picks. With no table isolated `refused` is never true, and the
/// pick is the one it always was.
pub(crate) fn pick_triggered(
    v: &Version,
    l0_trigger: usize,
    base: u64,
    multiplier: u64,
    pointers: &[Option<Bounds>],
    refused: &mut dyn FnMut(&Pick) -> bool,
) -> Option<Pick> {
    if v.levels.first().is_some_and(|l0| l0.len() >= l0_trigger)
        && let Some(p) = pick_l0(v)
        && !refused(&p)
    {
        return Some(p);
    }
    for level in 1..v.levels.len().min(MAX_LEVELS - 1) {
        let tables = &v.levels[level];
        if tables.is_empty() || level_bytes(tables) <= level_target(base, multiplier, level) {
            continue;
        }
        let first = match pointers.get(level) {
            Some(Some(p)) => bounds::next_after(tables, handle_bounds, p),
            _ => 0,
        };
        for k in 0..tables.len() {
            let p = pick_table(v, level, &tables[(first + k) % tables.len()]);
            if !refused(&p) {
                return Some(p);
            }
        }
    }
    None
}

/// `DbStats::compaction_backlog_bytes`: the bytes that [`pick_triggered`]'s
/// triggers ask to move down now, by the same rules: all of L0 at its trigger,
/// and each deeper level's bytes above its target.
pub(crate) fn backlog(v: &Version, l0_trigger: usize, base: u64, multiplier: u64) -> u64 {
    let l0 = match v.levels.first() {
        Some(l0) if l0.len() >= l0_trigger => level_bytes(l0),
        _ => 0,
    };
    (1..v.levels.len().min(MAX_LEVELS - 1)).fold(l0, |acc, level| {
        let over =
            level_bytes(&v.levels[level]).saturating_sub(level_target(base, multiplier, level));
        acc.saturating_add(over)
    })
}

/// The first table of `pick`'s inputs (upper, then lower) that `bad` holds, by
/// file number.
pub(crate) fn first_bad<V>(pick: &Pick, bad: &std::collections::BTreeMap<u64, V>) -> Option<u64> {
    if bad.is_empty() {
        return None;
    }
    pick.inputs()
        .map(|(_, t)| t.meta.number)
        .find(|n| bad.contains_key(n))
}

/// The drop rule (see the module docs), fed one user key's versions at a
/// time, newest first. Shared by compaction and flush so the two cannot drift
/// apart.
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

/// A table builder's charge to the background share: what `Table2Builder`
/// buffers (its open group, the large values it owns, the filter hashes and
/// the index entries), released when the builder finishes or is dropped. A
/// compaction's or a flush's builder owns no large value: it leaves them in
/// the inputs or the memtable until its `finish`, which charges the 1 MiB
/// buffer it copies them through.
#[derive(Debug)]
struct Background(Charge);

impl BuildCharge for Background {
    fn set(&mut self, bytes: u64) {
        self.0.set(bytes);
    }
}

/// The name a flush or a compaction writes table `number` under:
/// `build-{number:016x}.gtb`. No manifest ever names such a file, so an open
/// for writing deletes the ones a crash left.
pub(crate) fn build_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("build-{number:016x}.gtb"))
}

/// Gives the tables `numbers`, each written and synced under
/// [`build_path`], their final names. A step calls it once, for all of its
/// tables, as late as it can: right before the `sync_dir` that precedes the
/// manifest edit. Only a crash between the first rename and that edit leaves
/// a finished table no manifest lists, which the next open moves to `lost/`.
pub(crate) fn place_tables(
    fs: &dyn Fs,
    dir: &Path,
    numbers: impl IntoIterator<Item = u64>,
) -> Result<()> {
    for n in numbers {
        fs.rename(&build_path(dir, n), &table_path(dir, n))?;
    }
    Ok(())
}

/// A table v2 being written: a flush's or a compaction output's. Its identity
/// is the file number, the store's uuid and shard, and the table's own
/// `Fs::nonce` draw, taken when the table is created; its pages stream to the
/// file through a `FileSink`, and what the builder buffers is charged to the
/// background share.
#[derive(Debug)]
pub(crate) struct Output {
    builder: Table2Builder<FileSink>,
    id: ObjectIdentity,
    /// Distinct user keys added.
    keys: u64,
    /// The packed writer, when the table's codec is simdlz; `None`: every
    /// entry goes to the builder as it comes.
    packer: Option<Box<pack::Packer>>,
}

impl Output {
    /// Creates table `number` in `dir` under its final name (the file must
    /// not exist): a repair's, which writes no `build-` file. Its values are
    /// encoded as `encode` says (`None`: codec 0).
    pub(crate) fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        origin: &Identity,
        opts: Table2Options,
        ledger: &Arc<Ledger>,
        encode: Option<&Encode>,
    ) -> Result<Output> {
        let path = table_path(dir, number);
        Output::create_at(fs, &path, number, origin, opts, ledger, encode)
    }

    /// [`Output::create`] of a flush's or a compaction's table, written under
    /// [`build_path`]: the caller must rename it ([`place_tables`]) before an
    /// edit lists it.
    pub(crate) fn create_build(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        origin: &Identity,
        opts: Table2Options,
        ledger: &Arc<Ledger>,
        encode: Option<&Encode>,
    ) -> Result<Output> {
        let path = build_path(dir, number);
        Output::create_at(fs, &path, number, origin, opts, ledger, encode)
    }

    fn create_at(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        origin: &Identity,
        opts: Table2Options,
        ledger: &Arc<Ledger>,
        encode: Option<&Encode>,
    ) -> Result<Output> {
        let id = ObjectIdentity {
            store_uuid: origin.store_uuid,
            origin_shard: origin.origin_shard,
            object_id: number,
            nonce: fs.nonce(),
        };
        let sink = FileSink::create(fs, path)?;
        let charge = Background(Charge::new(ledger, budget::Kind::Background, 0));
        let builder = Table2Builder::new(sink, opts, id)?.charged(Box::new(charge));
        Ok(Output {
            builder,
            id,
            keys: 0,
            packer: encode.map(|e| Box::new(pack::Packer::new(e.clone(), ledger))),
        })
    }

    /// With a packer, whether the output's stored size plus `pending` reaches
    /// `table_bytes` (`Packer::reaches`); `None` without one (the caller's raw
    /// estimate).
    pub(crate) fn reaches(&mut self, table_bytes: u64, pending: u64) -> Result<Option<bool>> {
        match self.packer.as_mut() {
            Some(p) => p.reaches(&mut self.builder, table_bytes, pending).map(Some),
            None => Ok(None),
        }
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
        self.add_stored(key, seq, seq, kind, value, new_key)
    }

    /// [`Output::add`] of an entry stored at `seq` whose original seq is at
    /// most `original` (the footer's `max_seq` is the largest original seq).
    #[inline]
    pub(crate) fn add_stored(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        kind: Kind,
        value: &[u8],
        new_key: bool,
    ) -> Result<()> {
        match self.packer.as_mut() {
            Some(p) => p.push(&mut self.builder, key, seq, original, kind, value)?,
            None => self.builder.add_original(key, seq, original, kind, value)?,
        }
        self.keys += u64::from(new_key);
        Ok(())
    }

    /// [`Output::add_stored`] of a large value of a compaction's input or a
    /// flush's memtable, left there until the output's `finish` copies it.
    pub(crate) fn add_large(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        large: &LargeSource,
        new_key: bool,
    ) -> Result<()> {
        match self.packer.as_mut() {
            Some(p) => p.push_large(&mut self.builder, key, seq, original, large)?,
            None => self.builder.add_large_original(key, seq, original, large)?,
        }
        self.keys += u64::from(new_key);
        Ok(())
    }

    /// Distinct user keys added.
    pub(crate) fn keys(&self) -> u64 {
        self.keys
    }

    /// The table's range tombstones (canonical; an empty list means none),
    /// written as its section at `finish`.
    pub(crate) fn range_dels(&mut self, frags: Arc<FragList>) -> Result<()> {
        self.builder.range_dels(frags)
    }

    /// Writes the large region, filter, index and footer, syncs the file
    /// (not its directory entry: the caller's `sync_dir`) and closes it.
    /// Returns the table's manifest record: its size in whole pages, its
    /// key range, seqs and entries from the footer, its nonce and origin.
    pub(crate) fn finish(self) -> Result<TableMeta> {
        self.finish_attributed().map_err(|e| e.error)
    }

    /// [`Output::finish`], an error that came from copying a large value out
    /// of an input table naming that table.
    pub(crate) fn finish_attributed(self) -> std::result::Result<TableMeta, BuildError> {
        let Output {
            mut builder,
            id,
            packer,
            ..
        } = self;
        if let Some(mut p) = packer {
            p.finish(&mut builder)?;
        }
        Ok(Output::record(id, builder.finish_attributed()?)?)
    }

    /// The builder keeps no key hash: the output is finished by
    /// [`Output::finish_with_key_hashes`] (a flush, from its memtable). Before
    /// the first `add`.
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
        let Output {
            mut builder,
            id,
            packer,
            ..
        } = self;
        if let Some(mut p) = packer {
            p.finish(&mut builder)?;
        }
        Output::record(id, builder.finish_with_key_hashes(key_hashes)?)
    }

    /// The manifest record of the finished table. A table with a section is
    /// recorded by tag 8, with its extended bounds
    /// (`table2::extended_bounds`), its `rd_*` values from the footer and
    /// `rd_covered = 0` (a hint nothing computes yet); one without, by tag 7
    /// with its point bounds.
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
    /// The table v2 writer numbers.
    pub table_opts: Table2Options,
    /// The store's identity: every output's origin.
    pub identity: Identity,
    /// Cut outputs once they reach about this many bytes.
    pub table_bytes: u64,
    /// The oldest seq a reader can read at.
    pub oldest: Seq,
    /// No level below the output holds data, so tombstones at or below
    /// `oldest` hide nothing and are dropped.
    pub bottom: bool,
    /// `Options::lean_pages`. With `bottom`, a kept version at or below
    /// `oldest` that is not a tombstone is written with seq 0.
    pub lean: bool,
    /// The store's table cache: each output's builder charges its buffers
    /// to its ledger's background share (everything a table v2 builder
    /// buffers).
    pub tables: &'a Arc<TableCache>,
    /// The inputs' read size in pages (`P_c`, at most `READAHEAD_PAGES`), the
    /// I/O controller's when the job started.
    pub read_pages: u64,
    /// The section cap of an output, `Options::table_range_del_bytes`, in
    /// stream bytes.
    pub table_range_del_bytes: u64,
    /// The output builder's reserve, one compaction's term of the background
    /// reserve (`budget::reserve_terms`): a carry that falls back on the
    /// background share leaves this much free for the builder.
    pub builder_reserve: u64,
    /// The flush term's range tombstone part ([`flush_rd_part`]): the carry
    /// borrows at most one background share less it, and its fallback leaves
    /// it free.
    pub flush_rd_part: u64,
    /// For "nothing beneath": per level deeper than the output, from the
    /// shallowest, the tables of the picked version whose extended bounds meet
    /// the inputs' range (each level sorted and disjoint). Empty when `bottom`
    /// holds, or no input has fragments. Only compactions change levels 1 and
    /// deeper, and one runs at a time, so they do not change while the job
    /// runs.
    pub deeper: &'a [Vec<Arc<TableHandle>>],
    /// How the outputs encode their values (`None`: codec 0, the output
    /// level's codec under `compression.codec` and `bottommost_codec`).
    pub encode: Option<Encode>,
    /// Into how many parts the merge may be split, and what they may hold.
    pub split: Split<'a>,
}

impl Job<'_> {
    /// [`form_id`] of this job's outputs.
    fn form_id(&self) -> u64 {
        form_id(
            &self.table_opts,
            self.lean,
            self.table_bytes,
            self.encode.as_ref(),
        )
    }
}

/// What one [`run`]'s GC dropped, for the store's counters (`RangeDelStats`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GcDropped {
    /// Point versions dropped as covered by a fragment of `M` with
    /// `gc > p`, and the versions of the skipped inputs (all covered by a `gc`
    /// above them).
    pub versions: u64,
    /// Fragments of `M` whose floor was dropped.
    pub floors: u64,
    /// Lower inputs skipped, never loaded or read.
    pub skipped: u64,
    /// The size of their files.
    pub skipped_bytes: u64,
}

/// What [`run`] did.
#[derive(Debug)]
pub(crate) enum Ran {
    /// The outputs' manifest records, in key order; empty if every entry
    /// was dropped and no fragment was carried. And what GC dropped.
    Outputs(Vec<TableMeta>, GcDropped),
    /// The carry's merged fragments did not fit the background share (or
    /// `merge` returned `TooLarge`): the job ended before it created any
    /// output. The message names the totals.
    Refused(Refused),
    /// Reading one input table raised `Corruption`, or `UnsupportedVersion`.
    /// The job ended there, and every output it had created was removed
    /// (through `Fs`, then a directory sync): no edit names them.
    Corrupt(CorruptInput),
}

/// A `Corruption` a compaction raised while it read one of its input tables,
/// attributed to that table.
#[derive(Debug)]
pub(crate) struct CorruptInput {
    /// The table's file number.
    pub number: u64,
    /// Its level: the pick's level for an upper input, the output level
    /// for a lower one.
    pub level: usize,
    /// The read's error, a `Corruption` or an `UnsupportedVersion`.
    pub error: Error,
}

/// How [`merge`] failed. `Input` only for a `Corruption` (or an
/// `UnsupportedVersion`) read from one input table it can name; every other
/// error (an output's write or sync, an I/O error on an input, a `Corruption`
/// it cannot attribute) is `Other`, and the engine poisons the store on it.
enum Fail {
    Input(CorruptInput),
    Other(Error),
    /// A part of a split merge ended because another part failed.
    Stopped,
}

impl From<Error> for Fail {
    fn from(e: Error) -> Fail {
        Fail::Other(e)
    }
}

impl Fail {
    fn into_error(self) -> Error {
        match self {
            Fail::Input(c) => c.error,
            Fail::Other(e) => e,
            // Never the only failure of a job.
            Fail::Stopped => Error::InvalidArgument("compaction: a part was stopped".into()),
        }
    }
}

/// `e`, raised reading input table `number` (`None`: not known) of `pick`, as
/// a [`Fail`]: `Input` if it is a `Corruption` or an `UnsupportedVersion` and
/// `number` is one of `pick`'s inputs.
fn input_error(pick: &Pick, e: Error, number: Option<u64>) -> Fail {
    if !matches!(e, Error::Corruption(_) | Error::UnsupportedVersion { .. }) {
        return Fail::Other(e);
    }
    let level = number.and_then(|n| {
        let mut inputs = pick.inputs();
        inputs.find(|(_, t)| t.meta.number == n).map(|(l, _)| l)
    });
    match (number, level) {
        (Some(number), Some(level)) => Fail::Input(CorruptInput {
            number,
            level,
            error: e,
        }),
        _ => Fail::Other(e),
    }
}

/// The input table a merge step's [`Fault`] names. The merge's sources are, in
/// order, one per L0 upper input (`ReadSet::table`, in `pick.upper`'s order),
/// then one per level (`ReadSet::level`), which names its own table.
fn fault_table(pick: &Pick, f: Fault) -> Option<u64> {
    f.table.or_else(|| {
        (pick.level == 0)
            .then(|| pick.upper.get(f.source).map(|t| t.meta.number))
            .flatten()
    })
}

/// A refusal at the carry, with what it was short of. A refusal whose `need`
/// is at most `most` is a transient shortage: others held the room
/// (table-cache residents readers hold, pending bytes, the memtables' borrow,
/// a running flush's charge), and the store retries the pick once
/// [`carry_room`] reaches `need` again.
#[derive(Debug, Clone)]
pub(crate) struct Refused {
    /// The message; it names the totals.
    pub why: String,
    /// The carry's whole charge at the step refused (`u64::MAX` when no
    /// room can do: the merge's totals pass `FragList`'s limits, or
    /// `merge` returned `TooLarge`).
    pub need: u64,
    /// The room the carry had at the refusal ([`CarryCharge::room`]:
    /// borrowable plus fallback, its own charge included), measured after
    /// the borrow evicted what it could.
    pub room: u64,
    /// The most room this carry can ever have: the borrow cap within the
    /// metadata share's limit, plus the fallback ([`carry_most`]), less
    /// what the pick's own pinned tables keep of it.
    pub most: u64,
}

impl Refused {
    /// Whether the shortage was transient (others held the room), not the
    /// carry itself larger than any room a carry can have.
    pub(crate) fn transient(&self) -> bool {
        self.need <= self.most
    }
}

/// Merges the inputs of `pick` and writes the outputs (table v2), each synced
/// (the directory is not). Output numbers come from the store's shared counter
/// `next_file`; this runs under no engine lock. Returns the outputs' manifest
/// records in key order, each with its nonce (one `Fs::nonce` draw per output,
/// taken when the output is created); empty if every entry was dropped and no
/// fragment is carried.
///
/// The inputs' range tombstones are carried ([`gather`]): merged, pruned
/// against `oldest` and made canonical, then clipped at the output cuts
/// ([`Sections`]). If the carry does not fit the background share the job ends
/// before it creates any output: [`Ran::Refused`].
///
/// Before [`DropRule`], a version `(k, p)` is dropped when `gc(k) > p`, where
/// `gc(k)` is the newest sequence at or below `oldest` of the fragment of `M`
/// (the merged set before any floor drop) that holds `k`
/// ([`range_del::GcCursor`]). Every reader of the outputs reads at `S >=
/// oldest >= gc(k)`, so each honours that tombstone and none could see the
/// version. A dropped version is not passed to `DropRule`: a key's versions
/// come newest first, and every version below a covered one is covered too, so
/// the rule's state would not change what it keeps.
///
/// The outputs have their `build-` names ([`build_path`]); the caller renames
/// them. On `Err` some may exist on disk, and the next open deletes them.
///
/// A `Corruption` raised while reading one input table that the job can name
/// ([`input_error`]) ends the job with [`Ran::Corrupt`] instead, once every
/// output it created is removed. A failure to remove one is returned as `Err`.
///
/// A large merge is split by key range into parts ([`parts`]), each of which
/// writes its own outputs.
pub(crate) fn run(job: &Job<'_>, pick: &Pick, next_file: &AtomicU64) -> Result<Ran> {
    let plan = match parts::plan(job, pick) {
        Ok(p) => p,
        Err(Fail::Input(c)) => return Ok(Ran::Corrupt(c)),
        Err(e) => return Err(e.into_error()),
    };
    if let Some(plan) = plan {
        return parts::run(job, pick, next_file, &plan);
    }
    let mut w = Writer::new(job, pick, next_file, Part::default());
    match merge(job, pick, &mut w) {
        Ok(ran) => Ok(ran),
        Err(Fail::Input(c)) => {
            w.discard()?;
            Ok(Ran::Corrupt(c))
        }
        Err(e) => Err(e.into_error()),
    }
}

/// The body of [`run`], writing through `w`.
fn merge(job: &Job<'_>, pick: &Pick, w: &mut Writer<'_, '_>) -> std::result::Result<Ran, Fail> {
    // The upper inputs' lists first, then each level's below: which of its
    // inputs to skip is decided from the lists above it and their manifest
    // fields, before any of its lists is loaded. A skipped input is neither
    // loaded nor read; the caller's edit removes it with the others.
    //
    // Inputs that cannot fit are refused before their lists are loaded
    // ([`CarryFloor`]).
    let own = pick
        .inputs()
        .fold(0u64, |n, (_, t)| n.saturating_add(t.pinned_bytes()));
    let mut floor = CarryFloor::new(pick.level == 0);
    let mut lists = Vec::new();
    if let Some(refused) = floor
        .load(job, own, &pick.upper, &mut lists)
        .map_err(|(e, n)| input_error(pick, e, Some(n)))?
    {
        return Ok(Ran::Refused(refused));
    }
    // A skipped input's versions are all covered by a `gc` above them: each is
    // a version GC drops, counted as the merged ones are (`entries`, its
    // manifest field), so the counter does not depend on whether the input was
    // merged or skipped.
    let mut dropped = GcDropped::default();
    // The inputs of each level below the upper ones that are not skipped.
    let mut below: Vec<Vec<Arc<TableHandle>>> = Vec::with_capacity(pick.between.len() + 1);
    for (_, tables) in pick.levels().skip(1) {
        let skip = skips(job, tables, &lists);
        let mut kept = Vec::with_capacity(tables.len());
        for (t, skip) in tables.iter().zip(skip) {
            if skip {
                dropped.skipped += 1;
                dropped.versions = dropped.versions.saturating_add(t.meta.entries);
                dropped.skipped_bytes = dropped.skipped_bytes.saturating_add(t.meta.size);
            } else {
                kept.push(Arc::clone(t));
            }
        }
        if let Some(refused) = floor
            .load(job, own, &kept, &mut lists)
            .map_err(|(e, n)| input_error(pick, e, Some(n)))?
        {
            return Ok(Ran::Refused(refused));
        }
        below.push(kept);
    }
    // The carry first: a refusal must come before any output exists.
    let mut carry = match gather(job, lists, own)? {
        Ok(c) => c,
        Err(refused) => return Ok(Ran::Refused(refused)),
    };
    // `M`, when some fragment of it has `gc > 0` (it is charged with the
    // carry, which holds it until the job ends).
    let m = carry.as_mut().and_then(|c| c.gc.take());
    let mut gc = m
        .as_deref()
        .map(|l| range_del::GcCursor::new(l, job.oldest, planted(Canary::GcIgnoresOldest)));
    dropped.floors = carry.as_ref().map_or(0, |c| c.floors);
    // The inputs are read straight from their files (read ahead, every group
    // verified when reached), never through the block cache: a compaction
    // reads each page once, and its inputs are about to be deleted.
    //
    // L0's upper inputs overlap, so each is its own source. A deeper
    // level's are sorted and disjoint, so they share one level source,
    // which opens one table at a time: a whole-level pick then holds one table
    // iterator per level, as a triggered pick does, not one per input table.
    //
    // Inputs are loaded through the table cache as they are reached: every L0
    // table is loaded already.
    let mut set = ReadSet::compaction(job.read_pages.min(w.part.read_pages));
    if pick.level == 0 {
        for t in &pick.upper {
            set.table(t)
                .map_err(|e| input_error(pick, e, Some(t.meta.number)))?;
        }
    } else if !pick.in_place() {
        set.level(&pick.upper);
    }
    for tables in below.iter().filter(|l| !l.is_empty()) {
        set.level(tables);
    }
    let part = w.part;
    let mut it = MergingIter::new_attributed(set.sources(std::iter::empty()), part.from)
        .map_err(|(e, f)| input_error(pick, e, fault_table(pick, f)))?;

    // The output list, for Z4's debug assertion.
    #[cfg(debug_assertions)]
    let z4_list: Option<Arc<FragList>> = carry.as_ref().map(|c| Arc::clone(&c.list));
    w.sections = carry.map(|c| Sections::new(c, job.table_range_del_bytes));
    // The current user key, in a buffer reused from key to key: the merge
    // lends each entry, and only kept ones are copied (into the output).
    let mut cur_key: Vec<u8> = Vec::new();
    let mut started = false;
    // Whether the current user key has no version in `out` yet.
    let mut new_key = true;
    let mut rule = DropRule::new(job.oldest, job.bottom);
    // `gc` of the current user key (0 with no cursor: nothing dropped).
    let mut key_gc: Seq = 0;
    // Z0 and Z1, once per job (a compaction's output level is at least 1). The
    // canaries drop one condition each.
    let zero = (job.lean || planted(Canary::Seq0IgnoresOption))
        && (job.bottom || planted(Canary::Seq0NotBottom));
    let above_oldest = planted(Canary::Seq0AboveOldest);
    let tombstones = planted(Canary::Seq0Tombstone);
    // An input entry already stored at 0 (zeroed by an earlier job) has lost
    // its original seq; the largest `max_seq` of the inputs that hold such
    // entries (`min_seq` 0) bounds it.
    let zero_bound = pick
        .inputs()
        .filter(|(_, t)| t.meta.min_seq == 0)
        .map(|(_, t)| t.meta.max_seq)
        .max()
        .unwrap_or(0);
    // Z4 checked in debug builds against the output list, after the floor
    // drop: `gc(k)` over it is 0 for every key zeroed.
    #[cfg(debug_assertions)]
    let mut z4 = z4_list
        .as_deref()
        .map(|l| range_del::GcCursor::new(l, job.oldest, false));
    let key_limit = budget::output_key_limit(job.table_bytes).min(part.most_keys);
    let cuts = !pick.cuts.is_empty();
    while let Some(wi) = it.current() {
        let s = it.source(wi);
        let (key, seq, kind) = (s.key(), s.seq(), s.kind());
        if !started || cur_key.as_slice() != key {
            // The next part's first key: this one has every version of the
            // keys before it.
            if part.to.is_some_and(|end| key >= end) {
                break;
            }
            if part.stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Err(Fail::Stopped);
            }
            // A user-key boundary: the only place an output with entries
            // may be cut. The section cap first (it may cut before `key`),
            // then the size rule, which counts the pending section bytes.
            let last = started.then_some(cur_key.as_slice());
            if cuts {
                w.planned_cuts(last, Some(key))?;
            }
            let pending = w.section_cap(last, Some(key))?;
            let cut = match w.out.as_mut() {
                None => false,
                Some((b, size)) => {
                    b.keys() >= key_limit
                        // A packed output is cut on its stored bytes.
                        || match b.reaches(job.table_bytes, pending)? {
                            Some(r) => r,
                            None => size.saturating_add(pending) >= job.table_bytes,
                        }
                }
            };
            if cut {
                w.cut(Some(key))?;
            }
            cur_key.clear();
            cur_key.extend_from_slice(key);
            started = true;
            new_key = true;
            rule.next_key();
            if let Some(c) = gc.as_mut() {
                key_gc = c.gc(key);
            }
        }
        if seq < key_gc {
            // Covered at or below `oldest`; not passed to the rule.
            dropped.versions += 1;
        } else if rule.keep(seq, kind) {
            // Z2 and Z3; Z4 holds by the floor drop.
            let tomb = kind == Kind::Tombstone;
            let zeroed = zero
                && seq != 0
                && (seq <= job.oldest || above_oldest || (tomb && tombstones))
                && (!tomb || tombstones);
            #[cfg(debug_assertions)]
            if zeroed && let Some(c) = z4.as_mut() {
                debug_assert_eq!(
                    c.gc(key),
                    0,
                    "compaction: Z4: a version zeroed under a carried fragment at or below oldest"
                );
            }
            let (stored, original) = match seq {
                0 => (0, zero_bound),
                _ if zeroed => (0, seq),
                _ => (seq, seq),
            };
            // A packed value is decoded here, for a kept entry only; its
            // failure fails the input as a step's would.
            match s.value() {
                Ok(Val::Bytes(value)) => {
                    let (b, size) = w.open()?;
                    if b.keys() == 0 && *size == 0 {
                        new_key = true;
                    }
                    b.add_stored(key, stored, original, kind, value, new_key)?;
                    *size = size
                        .saturating_add(key.len() as u64)
                        .saturating_add(value.len() as u64)
                        .saturating_add(ENTRY_OVERHEAD);
                }
                // It stays in its table until the output's `finish` copies it.
                Ok(Val::Large(at)) => {
                    let large = match at.input() {
                        Ok(l) => LargeSource::Input(l),
                        Err(e) => return Err(input_error(pick, e, fault_table(pick, s.fault(wi)))),
                    };
                    keep_large(w, key, (stored, original), &large, new_key)?;
                }
                Err(e) => return Err(input_error(pick, e, fault_table(pick, s.fault(wi)))),
            }
            new_key = false;
        }
        // The step reads only the winner, `wi`.
        if let Err(e) = it.advance() {
            let f = it.source(wi).fault(wi);
            return Err(input_error(pick, e, fault_table(pick, f)));
        }
    }
    let last = started.then_some(cur_key.as_slice());
    w.planned_cuts(last, None)?;
    w.section_cap(last, None)?;
    w.cut(None)?;
    Ok(Ran::Outputs(std::mem::take(&mut w.outputs), dropped))
}

/// Adds a kept entry whose value is large to the output, by reference, under
/// its `(stored, original)` seqs. Out of line: the merge loop keeps the code of
/// the values it copies.
#[cold]
#[inline(never)]
fn keep_large(
    w: &mut Writer<'_, '_>,
    key: &[u8],
    (stored, original): (Seq, Seq),
    large: &LargeSource,
    new_key: bool,
) -> Result<()> {
    let (b, size) = w.open()?;
    let new_key = new_key || (b.keys() == 0 && *size == 0);
    b.add_large(key, stored, original, large, new_key)?;
    *size = size
        .saturating_add(key.len() as u64)
        .saturating_add(large.len() as u64)
        .saturating_add(ENTRY_OVERHEAD);
    Ok(())
}

/// The keys one merge writes, and what it shares with the other parts of its
/// job. The default is a whole job.
#[derive(Clone, Copy)]
struct Part<'j> {
    /// The first user key it takes; `None`: from the first.
    from: Option<&'j [u8]>,
    /// The first user key it leaves to the next part; `None`: to the last.
    to: Option<&'j [u8]>,
    /// The most distinct keys of one output, if fewer than
    /// `budget::output_key_limit`.
    most_keys: u64,
    /// The pages it reads ahead, if fewer than the job's.
    read_pages: u64,
    /// Set once a part failed: the others end.
    stop: Option<&'j AtomicBool>,
    /// What the parts' encoders share.
    encoders: Option<&'j Arc<pack::Shared>>,
}

impl Default for Part<'_> {
    fn default() -> Self {
        Part {
            from: None,
            to: None,
            most_keys: u64::MAX,
            read_pages: u64::MAX,
            stop: None,
            encoders: None,
        }
    }
}

/// The outputs of one [`run`], or of one part of it, as they are written.
struct Writer<'j, 'a> {
    job: &'j Job<'a>,
    /// Names the input a finishing output failed to read.
    pick: &'j Pick,
    next_file: &'j AtomicU64,
    /// The number of every output created, finished or not: what
    /// [`Writer::discard`] removes. An output whose `finish` failed is in
    /// neither `out` nor `outputs`.
    created: Vec<u64>,
    outputs: Vec<TableMeta>,
    /// The output being written and its estimated entry bytes.
    out: Option<(Output, u64)>,
    /// The carried fragments, if any input had some.
    sections: Option<Sections>,
    /// How many of `pick.cuts` were made.
    planned: usize,
    part: Part<'j>,
}

impl<'j, 'a> Writer<'j, 'a> {
    fn new(
        job: &'j Job<'a>,
        pick: &'j Pick,
        next_file: &'j AtomicU64,
        part: Part<'j>,
    ) -> Writer<'j, 'a> {
        Writer {
            job,
            pick,
            next_file,
            created: Vec::new(),
            outputs: Vec::new(),
            out: None,
            sections: None,
            planned: 0,
            part,
        }
    }

    /// The open output, created if there is none.
    #[inline(always)]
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

    /// The job failed on a corrupt input: every output it created, finished or
    /// open, is removed through `Fs`, then the directory is synced. No edit
    /// named any of them, so nothing else refers to them. An error here is
    /// returned (the engine poisons).
    fn discard(&mut self) -> Result<()> {
        let numbers = std::mem::take(&mut self.created);
        self.outputs.clear();
        // Closes the file (its builder and charge go with it).
        drop(self.out.take());
        remove_outputs(self.job, &numbers)
    }

    fn create(&mut self) -> Result<Output> {
        let n = alloc_shared(self.next_file)?;
        let mut out = Output::create_build(
            self.job.fs,
            self.job.dir,
            n,
            &self.job.identity,
            self.job.table_opts,
            self.job.tables.ledger(),
            self.job.encode.as_ref(),
        )?;
        self.created.push(n);
        if let (Some(p), Some(s)) = (out.packer.as_mut(), self.part.encoders) {
            p.share(Arc::clone(s));
        }
        let bottom = self.job.bottom.then_some(self.job.oldest);
        out.builder.set_form(self.job.form_id(), bottom);
        Ok(out)
    }

    /// Ends the open output at `c` (the first key of the next output;
    /// `None`: the last output): its section is the carried fragments in
    /// `[lo, c)`. An output with entries is finished whatever its
    /// section; one with no entries only if its section is not empty
    /// (an entry-free table); none is written with neither.
    ///
    /// Finishing reads the large values the output took from the inputs, so a
    /// corrupt one is found here: `Fail::Input`, as if the merge had read it.
    fn cut(&mut self, c: Option<&[u8]>) -> std::result::Result<(), Fail> {
        let piece = match self.sections.as_mut() {
            Some(sec) => sec.take(c)?,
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
        let meta = b
            .finish_attributed()
            .map_err(|BuildError { error, input }| match input {
                Some(_) => input_error(self.pick, error, input),
                None => Fail::Other(error),
            })?;
        self.outputs.push(meta);
        Ok(())
    }

    /// Ends an output at each of `pick.cuts` up to `next`, the key about to be
    /// read (`None`: at all that are left), as the size rule cuts at `next`.
    /// `last` as in [`Writer::section_cap`]; the cuts up to it were made
    /// before it was written, so each is above it.
    fn planned_cuts(
        &mut self,
        last: Option<&[u8]>,
        next: Option<&[u8]>,
    ) -> std::result::Result<(), Fail> {
        let pick = self.pick;
        while let Some(c) = pick.cuts.get(self.planned)
            && next.is_none_or(|k| c.as_slice() <= k)
        {
            self.planned += 1;
            self.section_cap(last, Some(c))?;
            self.cut(Some(c))?;
        }
        Ok(())
    }

    /// The section cap at a user-key boundary: `last` is the user key the open
    /// output (if any) holds last, `next` the key about to be read (`None`:
    /// the merge's end). While the fragments pending for the open output up to
    /// just past `next` pass the cap with more than one piece, the output is
    /// cut at the largest point in `(last, next]` (just past `last`, a
    /// fragment start, or `next`) that keeps its section within the cap, or at
    /// the next fragment start if none does (one fragment over the cap alone,
    /// written whole). Returns the pending section bytes then, for the size
    /// rule.
    ///
    /// Every iteration advances the open output's lower bound strictly (a cut
    /// at a key above it, at most `next`; or the last cut, open above, at the
    /// merge's end) or returns an error. The candidates lie in a finite set
    /// above that bound, so the loop ends.
    fn section_cap(
        &mut self,
        last: Option<&[u8]>,
        next: Option<&[u8]>,
    ) -> std::result::Result<u64, Fail> {
        loop {
            let Some(sec) = self.sections.as_mut() else {
                return Ok(0);
            };
            // `last` belongs to the open output only while it is open.
            let last = if self.out.is_some() { last } else { None };
            match sec.step(last, next)? {
                Step::Done(bytes) => return Ok(bytes),
                Step::Cut(c) => self.cut(c.as_deref())?,
            }
        }
    }
}

/// Removes the outputs `numbers`, each closed and under its `build-` name,
/// then syncs the directory ([`Writer::discard`]).
fn remove_outputs(job: &Job<'_>, numbers: &[u64]) -> Result<()> {
    if numbers.is_empty() || planted(Canary::KeepsFailedOutputs) {
        return Ok(());
    }
    for &n in numbers {
        job.fs.remove(&build_path(job.dir, n))?;
    }
    job.fs.sync_dir(job.dir)?;
    Ok(())
}

/// One step of [`Writer::section_cap`].
#[derive(Debug, PartialEq)]
enum Step {
    /// The pending section, up to just past `next`, is committed: its
    /// bytes.
    Done(u64),
    /// Cut the open output here first (`None`: the last cut, open above).
    Cut(Option<Vec<u8>>),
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

/// A fragment's record bytes in the section stream: three varints, its bounds
/// and its sequences.
fn record_bytes(start: &[u8], end: Option<&[u8]>, seqs: usize) -> u64 {
    let el = end.map_or(0, <[u8]>::len) as u64;
    varint_len(start.len() as u64)
        + varint_len(el)
        + varint_len(seqs as u64)
        + start.len() as u64
        + el
        + 8 * seqs as u64
}

/// A list's section stream bytes, what `table_range_del_bytes` caps.
pub(crate) fn section_bytes(l: &FragList) -> u64 {
    (0..l.len())
        .map(|i| record_bytes(l.start(i), l.end(i), l.seqs(i).len()))
        .sum()
}

/// The carry's merged fragments and the charge that holds them and room
/// for the largest piece an output can clip from them (admitted up front,
/// beside the output builder's reserve, by [`gather`]; every piece is built
/// within it; fix 4: [`CarryCharge`]).
#[derive(Debug)]
struct Carry {
    /// The output list `O`, clipped at the cuts; may be empty when `gc` is
    /// set.
    list: Arc<FragList>,
    /// `M`, the merged set before any floor drop, for the version drop's
    /// cursor; `None` when no fragment of it has `gc > 0`. May be `list`
    /// itself.
    gc: Option<Arc<FragList>>,
    /// Fragments of `M` whose floor was dropped.
    floors: u64,
    /// Held until the job ends: the lists' bytes (`M` and `O`) plus
    /// `piece_room`.
    charge: CarryCharge,
    /// The room admitted for one clip piece ([`piece_bound`]); one piece is
    /// alive at a time.
    piece_room: u64,
}

/// The carry's charge:
///
/// - **(b) Borrow first.** Each growth is borrowed from the metadata
///   share as far as it can be, as `Ledger::memtables_headroom` lets the
///   memtables borrow its unused bytes; what the borrow cannot cover falls
///   back to the background share, up to its limit less the output
///   builder's reserve (one compaction's term, `budget::reserve_terms`)
///   and less the flush term's range tombstone part, checked. The range
///   tombstone part is 0 at every derived list cap, so the fallback there is
///   exactly the share less the compaction term. When the borrow covers
///   everything, the carry takes nothing from the background share, so a flush
///   beside the compaction and the compaction's own builder both have their
///   terms free. Only a store whose metadata share cannot lend (held or pinned
///   tables fill it) falls back.
/// - **(c) The borrow evicts.** With a table cache, the borrow makes room
///   by demoting and evicting unpinned table-cache residents that nobody
///   holds ([`TableCache::borrow_evicting`]), the steps any metadata
///   growth takes, and never counts pending bytes as freed: the metadata
///   share stays within its limit throughout.
/// - **(d) The borrow cap** is one background share less the flush term's
///   range tombstone part ([`flush_rd_part`]).
///
/// The borrow is a metadata charge, so the table cache (which keeps the
/// share within its limit) and `memtables_headroom` both see it, and it
/// is admitted only within what the memtables have not borrowed already:
/// no byte is lent twice, no share passes its limit, and the live bytes
/// stay within the budget. Both parts are [`Charge`]s, so the whole
/// charge is released when the job ends, whether it wrote its outputs,
/// was refused or failed.
///
/// The charge only grows through [`CarryCharge::try_grow`] (checked; a refusal
/// changes nothing, though residents it evicted stay evicted);
/// [`CarryCharge::shrink_to`] only shrinks it.
#[derive(Debug)]
struct CarryCharge {
    ledger: Arc<Ledger>,
    /// The store's table cache, whose idle residents the borrow may evict
    /// (`None` in unit tests: no eviction).
    room: Option<Arc<TableCache>>,
    bg: Charge,
    bg_bytes: u64,
    meta: Charge,
    meta_bytes: u64,
    /// The most the background share may hold with the carry's part in
    /// it: its limit less the builder's reserve and the flush term's range
    /// tombstone part (the fallback).
    bg_limit: u64,
    /// (d): the most the carry borrows.
    borrow_cap: u64,
}

/// The flush term's range tombstone part, `range_del_flush_bytes(rd_cap) −
/// range_del_flush_bytes(derived_max)` for the configured list cap `rd_cap`
/// and the largest derived one (256 KiB): 0 for every derived cap. The carry
/// borrows at most one background share less it, and its fallback leaves it
/// free.
pub(crate) fn flush_rd_part(rd_cap: u64, derived_max: u64) -> u64 {
    budget::range_del_flush_bytes(rd_cap).saturating_sub(budget::range_del_flush_bytes(derived_max))
}

/// The `(keep, borrow_cap)` [`gather`] builds its [`CarryCharge`] with, for a
/// background share of `background` bytes, the output builder's reserve
/// `builder` and the flush term's range tombstone part `rd`: the fallback
/// leaves `builder + rd` free, and the borrow takes at most one background
/// share less `rd`.
fn carry_terms(background: u64, builder: u64, rd: u64) -> (u64, u64) {
    (builder.saturating_add(rd), background.saturating_sub(rd))
}

/// The room a carry has, read from the ledger's atomic counters alone (no
/// lock, no list): what it could borrow from the metadata share's unused bytes
/// (its limit less the memtables' borrow, less the live bytes, pending ones
/// included: they are never counted as freed), capped at `borrow_cap`, plus
/// the background share's unused bytes below `bg_limit`; `meta_bytes` and
/// `bg_bytes` are the carry's own charge (0 with none), which counts as its
/// room. `idle`: the table-cache residents' bytes the borrow could evict
/// (`TableCache::idle_bytes`), counted as freed; 0 where the counters alone
/// are read.
fn room_of(
    ledger: &Ledger,
    bg_limit: u64,
    borrow_cap: u64,
    meta_bytes: u64,
    bg_bytes: u64,
    idle: u64,
) -> u64 {
    let (memtables, bg_live, meta_live) = ledger.live();
    let lent = memtables.saturating_sub(ledger.limits.memtables);
    let meta_limit = ledger.limits.metadata.saturating_sub(lent);
    let borrowable = meta_bytes
        .saturating_add(meta_limit.saturating_add(idle).saturating_sub(meta_live))
        .min(borrow_cap);
    let fallback = bg_bytes.saturating_add(bg_limit.saturating_sub(bg_live));
    borrowable.saturating_add(fallback)
}

/// The room a carry would have now, with no carry charged ([`room_of`] at
/// [`carry_terms`]); a job's `builder_reserve` and `flush_rd_part`. Lock-free:
/// the ledger's atomic counters only.
pub(crate) fn carry_room(ledger: &Ledger, builder: u64, rd: u64) -> u64 {
    carry_room_with(ledger, builder, rd, 0)
}

/// [`carry_room`] with `idle` bytes of table-cache residents nobody holds
/// counted as room: the carry's borrow evicts them
/// ([`TableCache::borrow_evicting`]).
pub(crate) fn carry_room_with(ledger: &Ledger, builder: u64, rd: u64, idle: u64) -> u64 {
    let (keep, cap) = carry_terms(ledger.limits.background, builder, rd);
    room_of(
        ledger,
        ledger.limits.background.saturating_sub(keep),
        cap,
        0,
        0,
        idle,
    )
}

/// The most room a carry can ever have: the borrow cap within the metadata
/// share's limit, plus the background share less what the fallback leaves
/// free. A carry that needs more is refused whatever readers, flushes or the
/// memtables release.
pub(crate) fn carry_most(ledger: &Ledger, builder: u64, rd: u64) -> u64 {
    let (keep, cap) = carry_terms(ledger.limits.background, builder, rd);
    cap.min(ledger.limits.metadata)
        .saturating_add(ledger.limits.background.saturating_sub(keep))
}

impl CarryCharge {
    /// The room this carry has now, its own charge included ([`room_of`]).
    fn room(&self) -> u64 {
        room_of(
            &self.ledger,
            self.bg_limit,
            self.borrow_cap,
            self.meta_bytes,
            self.bg_bytes,
            0,
        )
    }

    /// `keep`: the background bytes the fallback leaves free (one
    /// compaction's term and the flush term's range tombstone part);
    /// `borrow_cap`: (d). `room`: the table cache the borrow may evict
    /// from (c).
    fn new(
        ledger: &Arc<Ledger>,
        room: Option<&Arc<TableCache>>,
        keep: u64,
        borrow_cap: u64,
    ) -> CarryCharge {
        CarryCharge {
            ledger: Arc::clone(ledger),
            room: room.cloned(),
            bg: Charge::new(ledger, budget::Kind::Background, 0),
            bg_bytes: 0,
            meta: Charge::new(ledger, budget::Kind::Metadata, 0),
            meta_bytes: 0,
            bg_limit: ledger.limits.background.saturating_sub(keep),
            borrow_cap,
        }
    }

    fn bytes(&self) -> u64 {
        self.bg_bytes.saturating_add(self.meta_bytes)
    }

    /// The most the metadata share's counter may hold with the borrow in
    /// it: its limit less what the memtables borrowed from it already
    /// (their bytes over their own share, `Ledger::memtables_headroom`).
    fn meta_limit(&self) -> u64 {
        let (memtables, _, _) = self.ledger.live();
        let lent = memtables.saturating_sub(self.ledger.limits.memtables);
        self.ledger.limits.metadata.saturating_sub(lent)
    }

    /// Borrows up to `want` more bytes (c): with a table cache, evicting
    /// its idle unpinned residents as needed; without, only what the share
    /// has unused. Returns the bytes added to `meta` (not yet to
    /// `meta_bytes`).
    fn borrow(&mut self, want: u64) -> u64 {
        if want == 0 {
            return 0;
        }
        let limit = self.meta_limit();
        if let Some(cache) = &self.room {
            return cache.borrow_evicting(&mut self.meta, self.meta_bytes, want, limit);
        }
        let none = AtomicU64::new(0);
        loop {
            let (_, _, live) = self.ledger.live();
            let take = limit.saturating_sub(live).min(want);
            if take == 0 {
                return 0;
            }
            if self.meta.try_grow(self.meta_bytes + take, limit, &none) {
                return take;
            }
        }
    }

    /// Grows the charge to `total` only if it fits (b): borrowed first, up
    /// to `borrow_cap` (c: evicting idle residents), the
    /// rest from the background share within its limit less the builder's
    /// reserve and the flush term's range tombstone part. If not, nothing
    /// is charged. A charge at or above `total` is
    /// shrunk to it.
    fn try_grow(&mut self, total: u64) -> bool {
        let cur = self.bytes();
        if total <= cur {
            self.shrink_to(total);
            return true;
        }
        let extra = total - cur;
        let want = extra.min(self.borrow_cap.saturating_sub(self.meta_bytes));
        let lent = self.borrow(want);
        let rest = extra - lent;
        let nothing_pending = AtomicU64::new(0);
        if rest > 0
            && !self
                .bg
                .try_grow(self.bg_bytes + rest, self.bg_limit, &nothing_pending)
        {
            // Nothing charged: the borrow goes back.
            self.meta.set(self.meta_bytes);
            return false;
        }
        self.meta_bytes += lent;
        self.bg_bytes += rest;
        true
    }

    /// Shrinks the charge to `total`; a `total` above the charge changes
    /// nothing (growth goes through [`CarryCharge::try_grow`] only). The
    /// background part, the fallback, is returned first (the carry holds the
    /// background share only for what it could not borrow).
    fn shrink_to(&mut self, total: u64) {
        let cur = self.bytes();
        if total >= cur {
            return;
        }
        let less = cur - total;
        let from_bg = less.min(self.bg_bytes);
        self.bg_bytes -= from_bg;
        self.meta_bytes -= less - from_bg;
        self.bg.set(self.bg_bytes);
        self.meta.set(self.meta_bytes);
    }

    /// [`CarryCharge::try_grow`] with the background part leaving `free` more
    /// bytes below its limit: the output section's page buffer, which the
    /// output builder charges to the background share beside its reserve while
    /// it writes the section. On success the lowered limit stays, so every
    /// later growth (a piece past its room) leaves those bytes free too; on
    /// failure nothing changes.
    fn try_grow_leaving(&mut self, total: u64, free: u64) -> bool {
        let full = self.bg_limit;
        self.bg_limit = full.saturating_sub(free);
        if self.bg_bytes <= self.bg_limit && self.try_grow(total) {
            return true;
        }
        self.bg_limit = full;
        false
    }

    /// Makes the charge exactly `total`: a shrink, or a checked growth.
    /// `false` (nothing changed) when the growth does not fit.
    fn settle(&mut self, total: u64) -> bool {
        if total <= self.bytes() {
            self.shrink_to(total);
            true
        } else {
            self.try_grow(total)
        }
    }
}

// ---------------------------------------------------------------------------
// Upper bounds on a list's heap

/// `FenceIndex`'s buffer elements, at their 64-bit sizes (at most these on
/// any target): a tree node (16 `i32` lanes, one cache line), a level
/// (two `usize`), a long run's record (six `usize`), a leaf's run slot
/// (one `usize`). `fence_bound_covers_fence_index` checks the bound
/// against `FenceIndex::memory_bytes`, so a layout change there fails it.
const FENCE_NODE: u64 = 64;
const FENCE_LEVEL: u64 = 16;
const FENCE_RUN: u64 = 48;
const FENCE_SLOT: u64 = 8;
/// The most a long run of `m >= 17` entries costs a fence per entry: its
/// record, tree and levels (see [`fence_bound`]; `run_cost_per_entry`
/// checks it).
const FENCE_PER_RUN_ENTRY: u64 = 16;
// The tight case, a run of 17: two leaf nodes and a root, two levels.
const _: () = assert!(3 * FENCE_NODE + 2 * FENCE_LEVEL + FENCE_RUN <= 17 * FENCE_PER_RUN_ENTRY);
/// What `FenceIndex::build` allocates for a while besides what it keeps:
/// the head-A column, one `i32` per entry.
const FENCE_TRANSIENT: u64 = 4;
/// Fan-out of the fence's trees.
const FENCE_FANOUT: u64 = 16;

/// `(levels, nodes)` of a 16-ary tree over `m` heads, as `fence.rs`
/// shapes it: one level of `ceil(m/16)` nodes, then one over those, up to
/// a level of one node.
fn tree_shape(m: u64) -> (u64, u64) {
    let (mut levels, mut nodes, mut entries) = (0u64, 0u64, m);
    loop {
        let here = entries.div_ceil(FENCE_FANOUT);
        levels += 1;
        nodes = nodes.saturating_add(here);
        if here <= 1 {
            return (levels, nodes);
        }
        entries = here;
    }
}

/// An upper bound on the heap of the fence a flat list of `n` fragments whose
/// bounds take `key_bytes` bytes builds (0 at 16 or fewer: no fence), plus the
/// head-A column its build holds for a while. Monotone in both arguments. From
/// `FenceIndex::build`'s buffers:
///
/// - the head-A tree, `tree_shape(n)` exactly: nodes and levels;
/// - `leaf_run`, one slot per leaf node: `ceil(n/16)`;
/// - per long run (more than 16 equal heads A, so `m >= 17` entries) its
///   record, its tree (`tree_shape(m)`) and its levels: at most `16·m`
///   bytes. For `17 <= m <= 256` the tree has 2 levels and
///   `ceil(m/16) + 1` nodes: `64·ceil(m/16) + 144 <= 4m + 204 <= 16m`.
///   Above 256, with `L <= 1 + log16 m` levels and at most `m/15 + L`
///   nodes: `64m/15 + 80L + 48 <= 4.3m + 1.25m + 0.5m <= 16m`. The runs
///   are disjoint, so all of them take at most `16·n`;
/// - the prefixes: the common prefix (at most `MAX_KEY_LEN`), then per
///   run its prefix past it. A run's keys all share its prefix (they are
///   sorted between its first and last), so its `m >= 17` starts hold at
///   least `17·rcp` bytes: all runs' prefixes take at most
///   `key_bytes / 17`;
/// - the transient head-A column, 4 bytes an entry.
pub(crate) fn fence_bound(n: u64, key_bytes: u64) -> u64 {
    if n <= range_del::FENCE_ABOVE as u64 {
        return 0;
    }
    let (levels, nodes) = tree_shape(n);
    nodes
        .saturating_mul(FENCE_NODE)
        .saturating_add(levels.saturating_mul(FENCE_LEVEL))
        .saturating_add(n.div_ceil(FENCE_FANOUT).saturating_mul(FENCE_SLOT))
        .saturating_add(n.saturating_mul(FENCE_PER_RUN_ENTRY))
        .saturating_add(MAX_KEY_LEN as u64)
        .saturating_add(key_bytes / 17)
        .saturating_add(n.saturating_mul(FENCE_TRANSIENT))
}

/// An upper bound on the heap a flat list of these totals takes while it is
/// built and after: its columns, exactly ([`FragList::column_bytes`]: a
/// builder sizes its blocks to the totals), plus [`fence_bound`]. Every list
/// `merge`, `prune`, `clip`, `canonical` and `MemFrags::to_list` build is
/// sized so. Monotone in each argument.
pub(crate) fn list_bound(fragments: u64, seqs: u64, key_bytes: u64) -> u64 {
    FragList::column_bytes(fragments, seqs, key_bytes)
        .saturating_add(fence_bound(fragments, key_bytes))
}

/// [`list_bound`] of `l`'s totals: what a list derived from `l` by
/// `prune`, `clip` without new bounds, or `canonical` takes at most (each
/// keeps a subset of its fragments, sequences and bound bytes).
fn bound_of(l: &FragList) -> u64 {
    list_bound(l.len() as u64, l.seq_count(), l.key_bytes())
}

/// What `prune(l, ..)` allocates at most: its output, within
/// [`bound_of`]`(l)`, and its per-fragment decision column (one `usize`
/// per fragment of `l`) while it builds.
pub(crate) fn prune_bound(fragments: u64, seqs: u64, key_bytes: u64) -> u64 {
    list_bound(fragments, seqs, key_bytes).saturating_add(fragments.saturating_mul(8))
}

/// What a flush's range tombstone work holds at most for a memtable list of
/// these totals (`db::flush_range_dels`): the flat copy ([`list_bound`]) while
/// `prune` builds from it ([`prune_bound`]), then the pruned list while
/// `canonical` builds (at most [`list_bound`] again). Two lists at once, and
/// prune's column.
pub(crate) fn flush_list_bound(fragments: u64, seqs: u64, key_bytes: u64) -> u64 {
    list_bound(fragments, seqs, key_bytes).saturating_add(prune_bound(fragments, seqs, key_bytes))
}

/// The fewest bytes a fragment's record takes in a section stream
/// ([`record_bytes`]): three varints of at least one byte, and at least
/// one 8-byte sequence.
const MIN_RECORD: u64 = 11;

/// An upper bound on the heap of any piece [`Sections`] takes from `list` with
/// section cap `cap`: one section's worth of records plus one more fragment
/// (the largest), and never more than the whole list with two new bounds.
///
/// **What a piece is.** Every piece is `clip(list, lo, c)` at a cut `c`
/// made in one of three places, and in each it holds a fragment `X` (or
/// none) such that the records ([`record_bytes`], bounds clipped) of its
/// other fragments sum to at most `cap`:
///
/// 1. *[`Writer::section_cap`]'s cut, `choose` found a candidate within
///    the cap:* `measure` at `c` gave at most `cap`. Below the cap
///    `measure` adds every fragment ending by `c` whole and the one `c`
///    splits clipped, and no other fragment starts below `c`, so that sum
///    is the piece's records exactly: no `X` needed.
/// 2. *`choose`'s fallback (none fits):* the first pending fragment `a`
///    is alone over the cap. Cut past its end, the piece holds `a` and
///    only fragments starting at or below `last` (any start between
///    `a`'s end and `c` above `last` would be an earlier candidate);
///    those were committed at `succ(last)` with two or more pieces, so
///    within the cap, with the one `succ(last)` split as `X`. Cut at the
///    smallest candidate inside `a` (or with no candidate at all), the
///    piece is `a` alone, or `a` and the fragments committed at
///    `succ(last)` as above.
/// 3. *The size rule's cut at `key`, and the last cut:* `section_cap`
///    just committed at `succ(key)` (or the merge's end) with the pending
///    bytes within the cap or at most one piece. Cutting at `key <=
///    succ(key)` only shortens or drops fragments, and records grow with
///    their bounds, so the piece is within the cap, or is one fragment.
///
/// **From records to heap.** A record takes at least [`MIN_RECORD`] bytes
/// plus its bound bytes plus 8 per further sequence, so the other `o`
/// fragments number at most `cap / 11`, and their sequences `q` and bound
/// bytes `k` satisfy `8q + k <= cap`. A list's columns are `g(n) + 8q +
/// k` ([`FragList::column_bytes`]), so the piece's are at most
/// `column_bytes(o + 1, q_X, cap + k_X)`, where `X` holds at most the
/// list's longest sequence list and at most two bounds of `MAX_KEY_LEN`
/// (`lo` and `c` are user keys, successors of keys shorter than
/// `MAX_KEY_LEN`, or fragment starts). Its fence is within
/// [`fence_bound`] of `o + 1` fragments and `cap + k_X` bound bytes. Both
/// are monotone, so [`list_bound`] of those totals bounds the piece.
/// [`Sections::take`] still checks each piece against the room.
fn piece_bound(list: &FragList, cap: u64) -> u64 {
    let edges = 2 * MAX_KEY_LEN as u64;
    let whole = list_bound(
        list.len() as u64,
        list.seq_count(),
        list.key_bytes().saturating_add(edges),
    );
    let longest = (0..list.len())
        .map(|i| list.seqs(i).len() as u64)
        .max()
        .unwrap_or(0);
    let section = list_bound(
        (cap / MIN_RECORD).saturating_add(1),
        longest,
        cap.saturating_add(edges),
    );
    whole.min(section)
}

/// Stream bytes per range-tombstone section page (the page's payload less its
/// `used` and reserved words; table2's `RD_USED_MAX`, fixed by the format and
/// its goldens).
const SECTION_PAGE_STREAM: u64 = (PAYLOAD_END - 8) as u64;

/// An upper bound on the page buffer (`table2::write_section`: whole pages,
/// built at once, charged to the builder's background charge) of any output
/// section [`Sections`] takes from `list` with section cap `cap`. A piece's
/// stream is at most:
///
/// - the whole list's ([`section_bytes`]) with its two outer bounds
///   replaced by cut keys: each record grows by at most a bound of
///   `MAX_KEY_LEN` bytes and its length varint (10 bytes at most); or
/// - per [`piece_bound`], records of at most `cap` bytes plus one more
///   fragment `X`: three varints, two bounds of `MAX_KEY_LEN` and the
///   list's longest sequence list.
///
/// The pages are that stream over [`SECTION_PAGE_STREAM`] bytes a page,
/// rounded up, of `PAGE_SIZE` bytes each.
fn section_pages_bound(list: &FragList, cap: u64) -> u64 {
    if list.is_empty() {
        return 0;
    }
    let bound = MAX_KEY_LEN as u64 + 10;
    let whole = section_bytes(list).saturating_add(2 * bound);
    let longest = (0..list.len())
        .map(|i| list.seqs(i).len() as u64)
        .max()
        .unwrap_or(0);
    let x = (3 * 10 + 2 * MAX_KEY_LEN as u64).saturating_add(longest.saturating_mul(8));
    let stream = whole.min(cap.saturating_add(x));
    stream
        .div_ceil(SECTION_PAGE_STREAM)
        .saturating_mul(PAGE_SIZE as u64)
}

/// Whether `prune(l, oldest, |_, _| false)` would change `l`: some
/// fragment holds two sequences at or below `oldest`.
fn needs_prune(l: &FragList, oldest: Seq) -> bool {
    (0..l.len()).any(|i| {
        let q = l.seqs(i);
        q.len() - q.partition_point(|&s| s > oldest) >= 2
    })
}

/// Totals over the range tombstones of one side of a pick (its inputs of one
/// level).
#[derive(Debug, Default, Clone, Copy)]
struct SideTotals {
    /// Fragments: a loaded list's own, else the manifest's count.
    frags: u64,
    /// The sequences that every prune keeps: at least one per fragment.
    seqs: u64,
    /// The key bytes of the loaded lists.
    keys: u64,
    /// The fragments of the loaded lists.
    loaded: u64,
}

/// A lower bound on what a merge's carry is charged, from the inputs' manifest
/// records and the lists loaded so far. While lists load nothing is charged
/// for them (a list the cache evicted lives on in its `Arc`), so loading stops
/// as soon as the bound passes the most room a carry can have: such a merge is
/// refused whatever is freed.
///
/// **Why it is a lower bound.** [`gather`] charges [`list_bound`] of the
/// merged list's totals, and `list_bound` is monotone, so a lower bound on
/// each total is enough. Take one side whose tables are disjoint, as those of
/// any level below L0 are:
/// - Its fragments start at distinct keys, and end at distinct keys. The
///   merge splits at every boundary of every input, so an output fragment
///   starts at each of those starts and one ends at each of those ends. The
///   output has at least the side's fragments and their key bytes.
/// - The output fragment that starts at an input fragment's start holds the
///   input's sequences. The prune before the merge drops no fragment and
///   only sequences at or below `oldest`, all but the newest. So the output
///   has at least one sequence per fragment, and all of a list's if they are
///   all above `oldest`.
///
/// Other inputs only add to the output, so each side bounds it alone. The
/// sides may hold the same ranges, which then merge into one fragment
/// each: the bound takes the largest side, never the sum. L0's tables
/// overlap one another, so its side is not counted (L0 cannot be split
/// either). Inputs that [`skips`] leaves out are not in the merge and
/// not counted, which is why the upper sides come first.
struct CarryFloor {
    /// The sides loaded so far, from the upper inputs'.
    sides: Vec<SideTotals>,
    /// The upper inputs are L0's.
    l0: bool,
}

impl CarryFloor {
    fn new(l0: bool) -> CarryFloor {
        CarryFloor {
            sides: Vec::new(),
            l0,
        }
    }

    fn bytes(&self) -> u64 {
        let counted = || self.sides.iter().skip(usize::from(self.l0));
        let most = |total: fn(&SideTotals) -> u64| counted().map(total).max().unwrap_or(0);
        list_bound(most(|s| s.frags), most(|s| s.seqs), most(|s| s.keys))
    }

    /// What the merge likely needs: the sides added, and the bounds of the
    /// lists not loaded as long as those of the loaded ones. For a refusal's
    /// `need`, which decides when the pick is tried again.
    fn likely(&self) -> u64 {
        let sum = |total: fn(&SideTotals) -> u64| {
            let sides = self.sides.iter().map(total);
            sides.fold(0, u64::saturating_add)
        };
        let frags = sum(|s| s.frags);
        let loaded = sum(|s| s.loaded).max(1);
        let keys = u128::from(sum(|s| s.keys)) * u128::from(frags) / u128::from(loaded);
        list_bound(
            frags,
            sum(|s| s.seqs),
            u64::try_from(keys).unwrap_or(u64::MAX),
        )
    }

    /// Pushes the non-empty lists of `tables`, the pick's next side, loading
    /// each table that is not loaded. `Some`: the merge cannot fit, found
    /// before the first load or after any. An error comes with the number of
    /// the table that raised it. `own`: see [`gather`].
    fn load(
        &mut self,
        job: &Job<'_>,
        own: u64,
        tables: &[Arc<TableHandle>],
        into: &mut Vec<Arc<FragList>>,
    ) -> std::result::Result<Option<Refused>, (Error, u64)> {
        let count = |t: &TableHandle| t.meta.rd.map_or(0, |rd| u64::from(rd.fragments));
        let all = tables.iter().fold(0u64, |n, t| n.saturating_add(count(t)));
        let at = self.sides.len();
        self.sides.push(SideTotals {
            frags: all,
            seqs: all,
            ..SideTotals::default()
        });
        if let Some(r) = self.refusal(job, own) {
            return Ok(Some(r));
        }
        for t in tables {
            let Some(l) = t.range_dels().map_err(|e| (e, t.meta.number))? else {
                continue;
            };
            if l.is_empty() {
                continue;
            }
            let n = l.len() as u64;
            let kept = if l.min_seq() > job.oldest {
                l.seq_count()
            } else {
                n
            };
            let side = &mut self.sides[at];
            side.frags = side.frags.saturating_sub(count(t)).saturating_add(n);
            side.seqs = side.seqs.saturating_sub(count(t)).saturating_add(kept);
            side.keys = side.keys.saturating_add(l.key_bytes());
            side.loaded = side.loaded.saturating_add(n);
            into.push(l);
            if let Some(r) = self.refusal(job, own) {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }

    fn refusal(&self, job: &Job<'_>, own: u64) -> Option<Refused> {
        let ledger = job.tables.ledger();
        let bytes = self.bytes();
        if bytes <= carry_most(ledger, job.builder_reserve, job.flush_rd_part) {
            return None;
        }
        let frags: Vec<String> = self.sides.iter().map(|s| s.frags.to_string()).collect();
        let what = format!(
            "at least the merge of its inputs' lists ({} fragments, level by level)",
            frags.join(" and ")
        );
        let room = carry_room(ledger, job.builder_reserve, job.flush_rd_part);
        Some(refused(
            job,
            own,
            room,
            &what,
            bytes,
            bytes.max(self.likely()),
        ))
    }
}

/// Per input of one level (`tables`, below the upper inputs), whether it is
/// skipped: its extended bounds (`TableBounds::of`) lie inside one run of
/// touching fragments of `U`, the merged lists of the inputs above that are not
/// skipped (`uppers`), whose every fragment has `gc` above both its `max_seq`
/// and its `rd_max_seq` ([`range_del::run_covers`]). Decided from the inputs'
/// manifest fields and `U` alone: none of their lists is loaded, none of their
/// files read.
///
/// - `gc` is never a fragment's newest sequence, only its newest at or
///   below `oldest`: a tombstone above `oldest` (a snapshot below it)
///   never justifies a skip.
/// - Only fragments of the levels above that the merge takes count, so two
///   inputs never justify skipping one another.
/// - A skipped input's versions are all below a `gc` that covers them,
///   so the merge would drop each one; its own fragments are below that `gc`
///   over their whole range, which `U`'s run, carried in `M`, covers (and
///   keeps, while anything lies beneath).
///
/// A quick bound first: every `gc` of `U` is at most the largest of the
/// uppers' `min(max_seq, oldest)`, so a lower input whose sequences reach
/// it is not walked.
fn skips(job: &Job<'_>, tables: &[Arc<TableHandle>], uppers: &[Arc<FragList>]) -> Vec<bool> {
    let mut skip = vec![false; tables.len()];
    if uppers.is_empty() || tables.is_empty() {
        return skip;
    }
    // The canaries: `SkipIgnoresSnapshot` reads each fragment's newest
    // sequence, not `gc`; `SkipIgnoresRdSeq` compares only `max_seq`.
    let newest = planted(Canary::SkipIgnoresSnapshot);
    let rd_seq = !planted(Canary::SkipIgnoresRdSeq);
    let top = uppers
        .iter()
        .map(|l| {
            if newest {
                l.max_seq()
            } else {
                l.max_seq().min(job.oldest)
            }
        })
        .max()
        .unwrap_or(0);
    let refs: Vec<&FragList> = uppers.iter().map(|a| &**a).collect();
    for (t, s) in tables.iter().zip(&mut skip) {
        let rd = if rd_seq {
            t.meta.rd.map_or(0, |r| r.max_seq)
        } else {
            0
        };
        let above = t.meta.max_seq.max(rd);
        *s = above < top
            && range_del::run_covers(&refs, job.oldest, newest, above, handle_bounds(t));
    }
    skip
}

/// The refusal of a carry that needed `bytes` for `what`. It records the
/// carry's whole charge (`need`) and the room it had then (`room`, its own
/// charge included, measured after the failed growth's borrow evicted what it
/// could), so the store can retry once the room is back. `own`: see
/// [`gather`].
fn refused(job: &Job<'_>, own: u64, room: u64, what: &str, bytes: u64, need: u64) -> Refused {
    let ledger = job.tables.ledger();
    let limit = ledger.limits.background;
    let meta_limit = ledger.limits.metadata;
    let builder = job.builder_reserve;
    let rd = job.flush_rd_part;
    let (_, borrow) = carry_terms(limit, builder, rd);
    let kept = borrow
        .min(meta_limit)
        .saturating_sub(borrow.min(meta_limit.saturating_sub(own)));
    let most = carry_most(ledger, builder, rd).saturating_sub(kept);
    let short = if need <= most {
        format!(
            "; a transient shortage: {room} B of room at the refusal, of the {most} B a \
             carry can have, the rest held by others (table-cache residents readers hold, \
             the memtables' borrow, a flush), so the pick is retried once the room is back"
        )
    } else {
        String::new()
    };
    Refused {
        why: format!(
            "the compaction's range tombstone carry needs {bytes} B for {what}, more than \
             the metadata share can lend ({meta_limit} B share, idle table-cache \
             residents evicted; at most {borrow} B borrowed) with what the background \
             share ({limit} B, less the output builder's reserve of {builder} B and the \
             flush term's range tombstone part of {rd} B) has free{short}; the job ends \
             before any output (the inputs' merged fragments are admitted whole, before GC \
             drops any of them)"
        ),
        need,
        room,
        most,
    }
}

/// A lower bound on what [`gather`] is charged at its merge, with `held` bytes
/// of pruned lists built, `pruned` the inputs taken so far and `rest` the
/// others: the lists still to prune, which stay until the merge is built, and
/// the merge. A prune with no floor dropped keeps every fragment, its bounds
/// and at least one of its sequences.
fn merge_floor(held: u64, pruned: &[Arc<FragList>], rest: &[&FragList], oldest: Seq) -> u64 {
    let more = rest
        .iter()
        .filter(|l| needs_prune(l, oldest))
        .map(|l| FragList::column_bytes(l.len() as u64, l.len() as u64, l.key_bytes()))
        .fold(held, u64::saturating_add);
    let all: Vec<&FragList> = pruned
        .iter()
        .map(|a| &**a)
        .chain(rest.iter().copied())
        .collect();
    let t = range_del::merged_totals(&all);
    more.saturating_add(list_bound(
        t.frags as u64,
        t.frags as u64,
        t.key_bytes as u64,
    ))
}

/// The carry: every input's list, pruned against `oldest` (with no floor
/// dropped: every reader reads at `S >= oldest`), merged and pruned again:
/// `M`, kept for the version drop while some fragment has `gc > 0`. Then `M`
/// pruned with the floor dropped where nothing lies beneath
/// ([`range_del::Beneath`] over [`Job::deeper`]) and made canonical: the
/// output list. Each list is charged before it is built, at an upper bound on
/// its heap ([`list_bound`]), and the charge settles to the list's exact bytes
/// after (a shrink; a growth would be checked); `merge` takes the charge as
/// its limit. `Ok(Err)` is the refusal at the carry, before any output: a
/// charge that does not fit, or `merge`'s `TooLarge`. `Ok(Ok(None)`: no input
/// has fragments.
///
/// `lists` are the inputs' non-empty lists: the upper inputs', then those
/// of the lower inputs not skipped (a skipped input's list is not in `M`).
/// `own`: the metadata bytes the pick's own pinned tables hold: no one else
/// can give them back, so a carry that needs them is not short of room others
/// hold.
fn gather(
    job: &Job<'_>,
    lists: Vec<Arc<FragList>>,
    own: u64,
) -> Result<std::result::Result<Option<Carry>, Refused>> {
    if lists.is_empty() {
        return Ok(Ok(None));
    }
    let ledger = job.tables.ledger();
    let (keep, cap) = carry_terms(
        ledger.limits.background,
        job.builder_reserve,
        job.flush_rd_part,
    );
    let mut charge = CarryCharge::new(ledger, Some(job.tables), keep, cap);
    let mut held = 0u64;
    let refuse = |charge: &CarryCharge, what: &str, bytes: u64, need: u64| {
        refused(job, own, charge.room(), what, bytes, need)
    };
    // Settles the charge at a list's exact bytes once it is built: a shrink
    // from its bound; a growth only if it fits.
    let settle = |charge: &mut CarryCharge, bytes: u64, what: &str| {
        if charge.settle(bytes) {
            Ok(())
        } else {
            Err(refuse(charge, what, bytes, bytes))
        }
    };
    // 1. Each input pruned against `oldest`.
    let oldest = job.oldest;
    let mut inputs: Vec<Arc<FragList>> = Vec::with_capacity(lists.len());
    let mut lists = lists.into_iter();
    while let Some(l) = lists.next() {
        if !needs_prune(&l, oldest) {
            inputs.push(l);
            continue;
        }
        let est = prune_bound(l.len() as u64, l.seq_count(), l.key_bytes());
        if !charge.try_grow(held.saturating_add(est)) {
            // Not only this list's part, or the pick would be tried again
            // after every small change of its inputs.
            let rest: Vec<&FragList> = std::iter::once(&l)
                .chain(lists.as_slice())
                .map(|a| &**a)
                .collect();
            let need = held
                .saturating_add(est)
                .max(merge_floor(held, &inputs, &rest, oldest));
            return Ok(Err(refuse(&charge, "an input's pruned list", est, need)));
        }
        let p = range_del::prune(&l, oldest, |_, _| false);
        held = held.saturating_add(p.memory_bytes());
        if let Err(why) = settle(&mut charge, held, "the inputs' pruned lists") {
            return Ok(Err(why));
        }
        inputs.push(Arc::new(p));
    }
    // 2. The merge, charged at its totals before it allocates.
    let refs: Vec<&FragList> = inputs.iter().map(|a| &**a).collect();
    let t = range_del::merged_totals(&refs);
    let want = list_bound(t.frags as u64, t.seqs as u64, t.key_bytes as u64);
    let totals = format!(
        "the merge of {} lists ({} fragments, {} sequences, {} key bytes)",
        refs.len(),
        t.frags,
        t.seqs,
        t.key_bytes
    );
    // No room can do for totals past `FragList`'s limits, or for a merge
    // that finds its bound too small: `need` is then `u64::MAX`.
    if !t.fits() {
        return Ok(Err(refuse(&charge, &totals, want, u64::MAX)));
    }
    if !charge.try_grow(held.saturating_add(want)) {
        let need = held.saturating_add(want);
        return Ok(Err(refuse(&charge, &totals, want, need)));
    }
    let merged = match range_del::merge(&refs, want) {
        Ok(m) => m,
        Err(FragError::TooLarge) => return Ok(Err(refuse(&charge, &totals, want, u64::MAX))),
        Err(e) => {
            return Err(Error::corruption(format!(
                "compaction: the inputs' range tombstones do not merge: {e}"
            )));
        }
    };
    drop(refs);
    drop(inputs);
    held = merged.memory_bytes();
    if let Err(why) = settle(&mut charge, held, &totals) {
        return Ok(Err(why));
    }
    // 3. Pruned again (the union of the inputs' lists can hold several
    //    sequences at or below `oldest`): `M`, each fragment with at most one
    //    sequence at or below `oldest`, its `gc`.
    let m = if needs_prune(&merged, oldest) {
        let est = prune_bound(merged.len() as u64, merged.seq_count(), merged.key_bytes());
        if !charge.try_grow(held.saturating_add(est)) {
            let need = held.saturating_add(est);
            return Ok(Err(refuse(&charge, "the merge's pruned list", est, need)));
        }
        let p = range_del::prune(&merged, oldest, |_, _| false);
        drop(merged);
        held = p.memory_bytes();
        if let Err(why) = settle(&mut charge, held, "the merge's pruned list") {
            return Ok(Err(why));
        }
        p
    } else {
        merged
    };
    // The admission covers `M`: it is kept, charged, for the version drop
    // while some fragment holds a sequence at or below `oldest` (a `gc > 0`);
    // else no version can be dropped and only the output list is kept.
    let m = Arc::new(m);
    let has_gc = !m.is_empty() && (m.min_seq() <= oldest || planted(Canary::GcIgnoresOldest));
    // `M`'s bytes while `gc` holds it, else 0.
    let kept_m = if has_gc { m.memory_bytes() } else { 0 };
    let gc = has_gc.then(|| Arc::clone(&m));
    // 4. The output list is `canonical(prune(M, oldest, nothing_beneath))`. A
    //    fragment's floor (its `gc`) is dropped when no table deeper than the
    //    output level meets its range; sequences above `oldest` always stay.
    //    Decided per fragment of `M`, before any clip. The drops are counted
    //    first, so that a job that drops none builds no copy of `M`.
    let drop_all = planted(Canary::DropWithDataBeneath);
    // The `Seq0KeepsFloor` canary: a bottom job that zeroes keeps every floor.
    let keeps_floor = job.bottom && planted(Canary::Seq0KeepsFloor);
    let floors = if !m.is_empty() && m.min_seq() <= oldest && !keeps_floor {
        let mut below = range_del::Beneath::new(job.deeper);
        (0..m.len())
            .filter(|&i| {
                m.seqs(i).last().is_some_and(|&q| q <= oldest)
                    && (drop_all || below.nothing(m.start(i), m.end(i)))
            })
            .count() as u64
    } else {
        0
    };
    let pruned = if floors == 0 {
        m
    } else {
        let est = prune_bound(m.len() as u64, m.seq_count(), m.key_bytes());
        if !charge.try_grow(held.saturating_add(est)) {
            let need = held.saturating_add(est);
            return Ok(Err(refuse(
                &charge,
                "the merge's list with its floors dropped",
                est,
                need,
            )));
        }
        let mut below = range_del::Beneath::new(job.deeper);
        let p = range_del::prune(&m, oldest, |s, e| drop_all || below.nothing(s, e));
        drop(m);
        held = kept_m.saturating_add(p.memory_bytes());
        if let Err(why) = settle(
            &mut charge,
            held,
            "the merge's list with its floors dropped",
        ) {
            return Ok(Err(why));
        }
        Arc::new(p)
    };
    let fin = if pruned.is_canonical() {
        pruned
    } else {
        let est = bound_of(&pruned);
        if !charge.try_grow(held.saturating_add(est)) {
            let need = held.saturating_add(est);
            return Ok(Err(refuse(
                &charge,
                "the merge's canonical list",
                est,
                need,
            )));
        }
        let c = range_del::canonical(&pruned);
        drop(pruned);
        held = kept_m.saturating_add(c.memory_bytes());
        if let Err(why) = settle(&mut charge, held, "the merge's canonical list") {
            return Ok(Err(why));
        }
        Arc::new(c)
    };
    // The `GcAfterFloorDrop` canary: the version drop reads the output
    // list, after the floor drop, not `M`.
    let gc = match gc {
        Some(_) if planted(Canary::GcAfterFloorDrop) => Some(Arc::clone(&fin)),
        g => g,
    };
    if fin.is_empty() && gc.is_none() {
        return Ok(Ok(None));
    }
    // 5. Admitted up front, before any output exists: the list held and room
    //    for its largest clip piece ([`piece_bound`], one section's worth plus
    //    one fragment), beside the output builder's reserve
    //    (`Output::create`'s charge). The list and the piece room stay charged
    //    until the job ends; the builder charges its own buffers as it writes.
    //    It is borrowed from the metadata share first (evicting idle
    //    table-cache residents), the rest from the background share less the
    //    builder's reserve and the flush term's range tombstone part
    //    ([`CarryCharge`]).
    //
    //    The admission also covers the output section's page buffer
    //    ([`section_pages_bound`]), which the builder charges to the
    //    background share beside its reserve while it writes the section: the
    //    carry's background part leaves it free
    //    ([`CarryCharge::try_grow_leaving`]). A refusal names it, and its need
    //    counts it (the room a carry has, borrow plus fallback, must cover the
    //    list, the piece and the pages for this to fit).
    let (piece, pages) = if fin.is_empty() {
        (0, 0)
    } else {
        (
            piece_bound(&fin, job.table_range_del_bytes),
            section_pages_bound(&fin, job.table_range_del_bytes),
        )
    };
    let need = held.saturating_add(piece);
    if !charge.try_grow_leaving(need, pages) {
        let all = need.saturating_add(pages);
        return Ok(Err(refuse(
            &charge,
            &format!(
                "the carried list ({held} B), its largest output piece ({piece} B) and that \
                 piece's section pages ({pages} B, charged by the output builder to the \
                 background share beside its reserve)"
            ),
            all,
            all,
        )));
    }
    Ok(Ok(Some(Carry {
        list: fin,
        gc,
        floors,
        charge,
        piece_room: piece,
    })))
}

/// The carried fragments' assignment to outputs: output `i` gets `clip(list,
/// cut[i-1], cut[i])`, the first open below and the last open above. The open
/// output's pending section is measured as the merge moves, from where it was
/// (`b`, `sum`), not from its start.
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
    /// Only pieces that exist are counted. Fragment `b` (the first not added)
    /// has a piece below `x` only if it starts below `x`; it is then either
    /// cut by `x` (its clipped record counted) or, when the loop stopped at
    /// the cap, one more piece at least.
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

    /// One step of [`Writer::section_cap`] with the open output's last key
    /// `last` (`None` when no output is open) and the next key `next`:
    /// commit up to just past `next` if the pending section is within the
    /// cap or one piece, else the cut [`Sections::choose`] makes, which
    /// must advance or this is an error.
    fn step(&mut self, last: Option<&[u8]>, next: Option<&[u8]>) -> Result<Step> {
        let succ_next = next.map(succ);
        let (bytes, pieces) = self.peek(succ_next.as_deref());
        if bytes <= self.cap || pieces <= 1 {
            self.commit(succ_next.as_deref());
            return Ok(Step::Done(bytes));
        }
        let c = self.choose(last, next);
        let advances = match (c.as_deref(), self.lo.as_deref(), next) {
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
                "compaction: the range tombstone section cap made no progress: cut {:?} with \
                 the output open at {:?}, its last key {:?}, the next key {:?}",
                c, self.lo, last, next
            )));
        }
        Ok(Step::Cut(c))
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
    /// a piece that began before `lo`). Built within the room [`gather`]
    /// admitted for the largest piece ([`piece_bound`]), which the carry's
    /// charge holds. The piece's totals are counted first, and a piece whose
    /// [`list_bound`] passes the room (none can, by [`piece_bound`]'s
    /// argument) grows the charge only if it fits, before the piece is built;
    /// if not, the job fails. Once the last output (open above) was cut, every
    /// later piece is empty.
    fn take(&mut self, c: Option<&[u8]>) -> Result<Option<Arc<FragList>>> {
        let list = Arc::clone(&self.carry.list);
        if self.a >= list.len() {
            // Every fragment ends at or below `lo`, or the last cut was
            // taken (`c` was `None`): nothing is left.
            return Ok(None);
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
        let need = clip_bound(&list, self.a, lo.as_deref(), c);
        debug_assert!(
            need <= self.carry.piece_room,
            "a piece's bound {need} B passes piece_bound's {} B",
            self.carry.piece_room
        );
        if need > self.carry.piece_room {
            let more = need - self.carry.piece_room;
            let total = self.carry.charge.bytes().saturating_add(more);
            if !self.carry.charge.try_grow(total) {
                return Err(Error::corruption(format!(
                    "compaction: a range tombstone piece takes up to {need} B, above the \
                     {} B admitted for one piece, and the budget has no room for the rest",
                    self.carry.piece_room
                )));
            }
            self.carry.piece_room = need;
        }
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
        Ok((!piece.is_empty()).then(|| Arc::new(piece)))
    }
}

/// [`list_bound`] of `clip(list, lo, hi)`'s totals, counted as `clip`
/// counts them, without building it. Fragments below `from` end at or
/// below `lo`, so `clip` keeps none of them.
fn clip_bound(list: &FragList, from: usize, lo: Option<&[u8]>, hi: Option<&[u8]>) -> u64 {
    let (mut frags, mut seqs, mut keys) = (0u64, 0u64, 0u64);
    for i in from..list.len() {
        let start = list.start(i);
        if hi.is_some_and(|h| start >= h) {
            break;
        }
        let s = match lo {
            Some(l) if l > start => l,
            _ => start,
        };
        let e = match (list.end(i), hi) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) => Some(x.min(y)),
        };
        if e.is_none_or(|e| s < e) {
            frags += 1;
            seqs += list.seqs(i).len() as u64;
            keys += (s.len() + e.map_or(0, <[u8]>::len)) as u64;
        }
    }
    list_bound(frags, seqs, keys)
}

#[cfg(test)]
mod carry_charge_tests {
    //! Fix 4: the carry's charge borrows the metadata share's unused bytes.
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

    /// The carry's charge with no table cache: a 2 MiB builder reserve, a 10
    /// MiB borrow cap.
    fn charge(l: &Arc<Ledger>) -> CarryCharge {
        CarryCharge::new(l, None, 2 * MB, 10 * MB)
    }

    #[test]
    fn borrow_first_then_fall_back_keeps_builder_reserve_free() {
        let l = ledger();
        let mut c = charge(&l);
        // (b): borrowed first, nothing from the background share.
        assert!(c.try_grow(5 * MB));
        assert_eq!(live(&l), (0, 5 * MB));
        // The 10 MiB cap (d), then the fallback.
        assert!(c.try_grow(12 * MB));
        assert_eq!(live(&l), (2 * MB, 10 * MB));
        // 8 MiB of background (10 less the 2 MiB reserve) at most.
        assert!(c.try_grow(18 * MB));
        assert_eq!(live(&l), (8 * MB, 10 * MB));
        assert!(!c.try_grow(18 * MB + 1));
        assert_eq!(live(&l), (8 * MB, 10 * MB), "a refusal changes nothing");
        // A shrink returns the fallback first.
        c.try_grow(9 * MB);
        assert_eq!(live(&l), (0, 9 * MB));
        c.try_grow(3 * MB);
        assert_eq!(live(&l), (0, 3 * MB));
        drop(c);
        assert_eq!(live(&l), (0, 0));
    }

    #[test]
    fn refusal_gives_the_borrow_back() {
        let l = ledger();
        let mut d = charge(&l);
        assert!(!d.try_grow(18 * MB + 1));
        assert_eq!(live(&l), (0, 0));
        // A background share another job holds: the fallback is checked
        // against the share's live bytes.
        let other = Charge::new(&l, budget::Kind::Background, 7 * MB);
        assert!(!d.try_grow(11 * MB + 1));
        assert_eq!(live(&l), (7 * MB, 0));
        assert!(d.try_grow(11 * MB));
        assert_eq!(live(&l), (8 * MB, 10 * MB));
        drop(d);
        drop(other);
        assert_eq!(live(&l), (0, 0));
    }

    #[test]
    fn borrow_sees_the_table_cache_and_the_memtables() {
        let l = ledger();
        // The table cache holds 25 MiB: 5 unused.
        let tc = Charge::new(&l, budget::Kind::Metadata, 25 * MB);
        let mut c = charge(&l);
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

    /// (d): the flush term's range tombstone part, 0 at every derived
    /// cap.
    #[test]
    fn flush_rd_part_is_zero_at_derived_caps() {
        let k = 256 << 10;
        assert_eq!(flush_rd_part(k, k), 0);
        assert_eq!(flush_rd_part(64 << 10, k), 0);
        let part = budget::range_del_flush_bytes(MB) - budget::range_del_flush_bytes(k);
        assert!(part > 0);
        assert_eq!(flush_rd_part(MB, k), part);
    }

    /// The room a carry has is exactly the most `try_grow` reaches, its own
    /// charge included, and a refused growth's need is above it; the same
    /// measure with no carry charged ([`carry_room`]) sees what others
    /// release, and nothing else moves it.
    #[test]
    fn room_is_what_try_grow_reaches() {
        let l = ledger();
        // `carry_terms` at a 2 MiB builder reserve and no rd part: the
        // borrow cap is the whole 10 MiB background share.
        let (keep, cap) = carry_terms(10 * MB, 2 * MB, 0);
        assert_eq!((keep, cap), (2 * MB, 10 * MB));
        assert_eq!(carry_most(&l, 2 * MB, 0), 10 * MB + 8 * MB);
        // Others hold 27 MiB of the metadata share and 5 MiB of the
        // background share: 3 MiB to borrow, 3 MiB to fall back on.
        let mut residents = Charge::new(&l, budget::Kind::Metadata, 27 * MB);
        let mut flush = Charge::new(&l, budget::Kind::Background, 5 * MB);
        assert_eq!(carry_room(&l, 2 * MB, 0), 6 * MB);
        let mut c = charge(&l);
        assert!(c.try_grow(4 * MB));
        assert_eq!(c.room(), 6 * MB, "its own charge counts as its room");
        let need = 6 * MB + 1;
        assert!(!c.try_grow(need));
        assert!(c.room() < need);
        assert!(c.try_grow(c.room()), "the room is reachable");
        drop(c);
        assert_eq!(carry_room(&l, 2 * MB, 0), 6 * MB, "a released carry");
        // Readers drop residents (their pending bytes leave the share).
        residents.set(20 * MB);
        assert_eq!(carry_room(&l, 2 * MB, 0), 10 * MB + 3 * MB, "capped");
        // The memtables' borrow is not room.
        l.charge_memtable(25 * MB);
        assert_eq!(carry_room(&l, 2 * MB, 0), 5 * MB + 3 * MB);
        l.release_memtable(25 * MB);
        flush.set(0);
        assert_eq!(carry_room(&l, 2 * MB, 0), 10 * MB + 8 * MB);
        assert_eq!(carry_room(&l, 2 * MB, 0), carry_most(&l, 2 * MB, 0));
        // The rd part leaves the fallback and the cap (d).
        assert_eq!(carry_most(&l, 2 * MB, MB), 9 * MB + 7 * MB);
        residents.set(0);
    }
}

#[cfg(test)]
mod bound_tests {
    //! The heap bounds and the section pieces.
    use super::*;
    use crate::budget::Limits;
    use crate::fs::SimRng;
    use crate::range_del::{FragListBuilder, MemFrags};

    const MB: u64 = 1 << 20;

    fn ledger() -> Arc<Ledger> {
        Arc::new(Ledger::new(Limits {
            budget: 1 << 40,
            memtables: 1 << 38,
            block_cache: 1 << 38,
            background: 1 << 38,
            metadata: 1 << 38,
        }))
    }

    /// The fence's share of `l`'s heap.
    fn fence_of(l: &FragList) -> u64 {
        l.memory_bytes() - FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes())
    }

    fn check_list(l: &FragList, ctx: &str) {
        let n = l.len() as u64;
        let fence = fence_of(l);
        let bound = fence_bound(n, l.key_bytes());
        assert!(
            fence + FENCE_TRANSIENT * n <= bound || (n <= 16 && fence == 0),
            "{ctx}: {n} fragments, {} key bytes: fence {fence} B (+{} transient) above its \
             bound {bound} B",
            l.key_bytes(),
            FENCE_TRANSIENT * n
        );
        assert!(
            l.memory_bytes() <= list_bound(n, l.seq_count(), l.key_bytes()),
            "{ctx}: list_bound"
        );
    }

    /// `len` fragments `[k, k\0)` whose starts come in runs of `run` equal
    /// 4-byte heads (`cp` 0: the last start begins with 0xff), each start
    /// `head4 ‖ pad ‖ j` (`j` two bytes).
    fn runs_list(len: usize, run: usize, pad: usize) -> FragList {
        // Exactly sized: `memory_bytes` counts capacities.
        let keys = (len - 1) * (2 * pad + 13) + 3;
        let mut b = FragListBuilder::with_capacity(len, len, keys);
        for i in 0..len - 1 {
            let g = (i / run) as u32;
            let mut k = g.to_be_bytes().to_vec();
            k.extend(std::iter::repeat_n(b'p', pad));
            k.extend_from_slice(&((i % run) as u16).to_be_bytes());
            let mut e = k.clone();
            e.push(0);
            b.push(&k, Some(&e), &[i as u64 + 1]).unwrap();
        }
        b.push(&[0xff], Some(&[0xff, 0]), &[len as u64]).unwrap();
        b.finish()
    }

    #[test]
    fn run_cost_per_entry() {
        for m in 17..=300_000u64 {
            let (levels, nodes) = tree_shape(m);
            let cost = FENCE_NODE * nodes + FENCE_LEVEL * levels + FENCE_RUN;
            assert!(cost <= FENCE_PER_RUN_ENTRY * m, "a run of {m}: {cost} B");
        }
    }

    #[test]
    fn fence_bound_covers_fence_index() {
        for &(len, run, pad) in &[
            (17, 17, 0),
            (18, 17, 0),
            (35, 17, 0),
            (100, 17, 0),
            (17 * 400 + 1, 17, 0),
            (17 * 4000 + 1, 17, 0),
            (17 * 300 + 1, 17, 1000),
            (5000, 100, 3),
            (70_000, 1, 0),
            (70_000, 257, 0),
            (70_000, 4097, 0),
        ] {
            let l = runs_list(len, run, pad);
            check_list(&l, &format!("runs of {run}, {len} fragments, pad {pad}"));
        }
        // What the carry builds: a merge, a prune, a clip, a canonical.
        let a = runs_list(3000, 17, 2);
        let b = runs_list(2000, 33, 5);
        let m = range_del::merge(&[&a, &b], u64::MAX).unwrap();
        check_list(&m, "merge");
        check_list(&range_del::prune(&m, 10, |_, _| false), "prune");
        check_list(&range_del::canonical(&m), "canonical");
        check_list(
            &range_del::clip(&m, Some(&[0, 0, 0, 9]), Some(&[0, 0, 0, 90])),
            "clip",
        );
    }

    /// A memtable list from `ops` (`(start, end)` inserted in order, each
    /// at the next sequence).
    fn mem_of(ops: impl IntoIterator<Item = (Vec<u8>, Option<Vec<u8>>)>) -> MemFrags {
        let mut m = MemFrags::new();
        for (i, (s, e)) in ops.into_iter().enumerate() {
            m = m.insert(&s, e.as_deref(), i as u64 + 1).unwrap();
        }
        m
    }

    /// `budget::range_del_flush_bytes` of a list's `bytes()` covers what a
    /// flush charges for it (`flush_list_bound` of its totals), and that
    /// covers the flat list.
    #[test]
    fn range_del_flush_bound_covers_lists() {
        let tiny = mem_of((0..20_000u32).map(|i| {
            let k = i.to_be_bytes()[1..].to_vec();
            let mut e = k.clone();
            e.push(0);
            (k, Some(e))
        }));
        let nested = mem_of((0..3000).map(|_| (b"a".to_vec(), Some(b"b".to_vec()))));
        let long = mem_of((0..300u32).map(|i| {
            let mut k = format!("{i:05}").into_bytes();
            k.resize(MAX_KEY_LEN, b'x');
            let mut e = k.clone();
            e[MAX_KEY_LEN - 1] = b'y';
            (k, Some(e))
        }));
        let mut spanned = mem_of((0..5000u32).map(|i| {
            let k = i.to_be_bytes().to_vec();
            let mut e = k.clone();
            e.push(0);
            (k, Some(e))
        }));
        for s in 0..20 {
            spanned = spanned.insert(b"", None, 10_000 + s).unwrap();
        }
        let single = mem_of([(b"k".to_vec(), Some(b"l".to_vec()))]);
        for (name, m) in [
            ("tiny", tiny),
            ("nested", nested),
            ("long", long),
            ("spanned", spanned),
            ("single", single),
        ] {
            let (mut f, mut q, mut k) = (0u64, 0u64, 0u64);
            for l in m.leaves() {
                f += l.len() as u64;
                q += l.seq_count();
                k += l.key_bytes();
            }
            let charge = flush_list_bound(f, q, k);
            let bound = budget::range_del_flush_bytes(m.bytes());
            assert!(
                charge <= bound,
                "{name}: {f} fragments, {q} seqs, {k} key bytes in {} B: the flush charges \
                 {charge} B, above the term's bound {bound} B",
                m.bytes()
            );
            let flat = m.to_list().unwrap();
            assert!(flat.memory_bytes() <= list_bound(f, q, k), "{name}: flat");
        }
    }

    #[test]
    fn carry_charge_grows_only_when_checked() {
        let l = Arc::new(Ledger::new(Limits {
            budget: 100 * MB,
            memtables: 20 * MB,
            block_cache: 40 * MB,
            background: 10 * MB,
            metadata: 30 * MB,
        }));
        let mut c = CarryCharge::new(&l, None, 10 * MB, 10 * MB);
        assert!(c.try_grow(4 * MB));
        assert_eq!(
            l.live(),
            (0, 0, 4 * MB),
            "M-B: nothing from the background share"
        );
        c.shrink_to(5 * MB);
        assert_eq!(c.bytes(), 4 * MB, "shrink_to never grows");
        assert!(c.settle(3 * MB));
        assert_eq!(c.bytes(), 3 * MB);
        assert!(!c.settle(10 * MB + 1), "past the borrow cap");
        assert_eq!(c.bytes(), 3 * MB, "a refused settle changes nothing");
        assert!(c.settle(10 * MB));
        drop(c);
        assert_eq!(l.live(), (0, 0, 0));
    }

    /// [`Sections::take`] with its piece room below the piece's need grows the
    /// carry's charge only through the checked growth. With no room in the
    /// budget (no borrow, no fallback) it returns an error before building the
    /// piece and charges nothing; with room it charges the difference first
    /// and raises the room to the need. In debug builds the bound's
    /// `debug_assert` fires first (`piece_bound`'s argument says no piece
    /// passes it), so the test expects that panic there.
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "passes piece_bound"))]
    fn take_past_piece_room_is_checked() {
        let l = Arc::new(Ledger::new(Limits {
            budget: 100 * MB,
            memtables: 20 * MB,
            block_cache: 40 * MB,
            background: 10 * MB,
            metadata: 30 * MB,
        }));
        let mut b = FragListBuilder::with_capacity(200, 200, 200 * 8);
        for i in 0..200u32 {
            let s = (2 * i).to_be_bytes();
            let e = (2 * i + 1).to_be_bytes();
            b.push(&s, Some(&e), &[u64::from(i) + 1]).unwrap();
        }
        let list = Arc::new(b.finish());
        let need = clip_bound(&list, 0, None, None);
        assert!(need > 0, "fixture");
        let cap = 1 << 20;

        // No room: no borrow (cap 0), no fallback (the whole background
        // share kept). The room starts at 0, below the piece's need.
        let carry = Carry {
            list: Arc::clone(&list),
            gc: None,
            floors: 0,
            charge: CarryCharge::new(&l, None, 10 * MB, 0),
            piece_room: 0,
        };
        let mut sec = Sections::new(carry, cap);
        let r = sec.take(None);
        assert!(
            r.is_err(),
            "a piece of up to {need} B past its 0 B room, with no room in the budget, must \
             fail the job before it is built, not be charged unchecked: {:?}",
            r.map(|p| p.map(|p| p.memory_bytes()))
        );
        assert_eq!(sec.carry.piece_room, 0, "a refused growth leaves the room");
        assert_eq!(
            sec.carry.charge.bytes(),
            0,
            "a refused growth charges nothing"
        );
        assert_eq!(l.live(), (0, 0, 0), "nothing charged to any share");
        drop(sec);

        // Room to borrow: the difference is charged first, then the piece
        // is built.
        let carry = Carry {
            list: Arc::clone(&list),
            gc: None,
            floors: 0,
            charge: CarryCharge::new(&l, None, 0, u64::MAX),
            piece_room: 0,
        };
        let mut sec = Sections::new(carry, cap);
        let piece = sec
            .take(None)
            .unwrap()
            .expect("the whole list as one piece");
        assert_eq!(piece.len(), list.len());
        assert_eq!(sec.carry.piece_room, need, "the room grew to the need");
        assert_eq!(
            sec.carry.charge.bytes(),
            need,
            "charged before it was built"
        );
        assert!(piece.memory_bytes() <= need);
        assert_eq!(l.live(), (0, 0, need), "borrowed from the metadata share");
        drop(sec);
        assert_eq!(l.live(), (0, 0, 0));
    }

    /// A random list: sorted disjoint fragments (some touching, some with
    /// an empty first start or an unbounded last), bounds of 1 to 24
    /// bytes over a small alphabet (or `MAX_KEY_LEN`), 1 to 4 sequences.
    fn random_list(rng: &mut SimRng) -> FragList {
        let n = 1 + rng.below(120) as usize;
        let mut keys: Vec<Vec<u8>> = (0..2 * n)
            .map(|_| {
                let len = if rng.chance(1, 40) {
                    MAX_KEY_LEN
                } else {
                    1 + rng.below(24) as usize
                };
                (0..len).map(|_| b'a' + rng.below(4) as u8).collect()
            })
            .collect();
        keys.sort();
        keys.dedup();
        if rng.chance(1, 5) {
            keys.insert(0, Vec::new());
        }
        let mut b =
            FragListBuilder::with_capacity(keys.len(), 4 * keys.len(), 2 * 1100 * keys.len());
        let mut i = 0;
        let mut seq = 1_000_000u64;
        while i + 1 < keys.len() {
            let unbounded = i + 2 >= keys.len() && rng.chance(1, 3);
            let q: Vec<u64> = (0..1 + rng.below(4)).map(|j| seq - j).collect();
            seq -= 10;
            let end = (!unbounded).then(|| keys[i + 1].clone());
            b.push(&keys[i], end.as_deref(), &q).unwrap();
            // Touching (the end is the next start) or a gap.
            i += if rng.chance(1, 2) { 1 } else { 2 };
        }
        b.finish()
    }

    /// The largest record of `l`.
    fn max_record(l: &FragList) -> u64 {
        (0..l.len())
            .map(|i| record_bytes(l.start(i), l.end(i), l.seqs(i).len()))
            .max()
            .unwrap_or(0)
    }

    /// [`Sections`] driven as [`run`] drives it, over random lists, user keys
    /// and section caps: every piece is within [`piece_bound`] (no growth past
    /// the room), and its records less its largest are within the cap.
    #[test]
    fn every_piece_within_piece_bound() {
        let ledger = ledger();
        for seed in 0..3000u64 {
            let mut rng = SimRng::new(seed);
            let list = Arc::new(random_list(&mut rng));
            let cap = 12 + rng.below(400);
            let mut keys: Vec<Vec<u8>> = (0..rng.below(60))
                .map(|_| {
                    if rng.chance(1, 4) && !list.is_empty() {
                        let i = rng.below(list.len() as u64) as usize;
                        list.start(i).to_vec()
                    } else if rng.chance(1, 10) {
                        (0..MAX_KEY_LEN)
                            .map(|_| b'a' + rng.below(4) as u8)
                            .collect()
                    } else {
                        let len = 1 + rng.below(24) as usize;
                        (0..len).map(|_| b'a' + rng.below(4) as u8).collect()
                    }
                })
                .collect();
            keys.sort();
            keys.dedup();
            let room = piece_bound(&list, cap);
            let carry = Carry {
                list: Arc::clone(&list),
                gc: None,
                floors: 0,
                charge: CarryCharge::new(&ledger, None, 0, u64::MAX),
                piece_room: room,
            };
            let mut sec = Sections::new(carry, cap);
            let ctx = format!("seed {seed}, cap {cap}, {} fragments", list.len());
            let mut pieces: Vec<Arc<FragList>> = Vec::new();
            let mut take = |sec: &mut Sections, c: Option<&[u8]>| {
                let p = sec.take(c).unwrap_or_else(|e| panic!("{ctx}: take: {e}"));
                assert_eq!(
                    sec.carry.piece_room, room,
                    "{ctx}: a piece passed piece_bound"
                );
                if let Some(p) = p {
                    assert!(p.memory_bytes() <= room, "{ctx}: piece heap");
                    let rec = section_bytes(&p);
                    assert!(
                        rec - max_record(&p) <= cap,
                        "{ctx}: a piece of {rec} B of records, its largest {} B",
                        max_record(&p)
                    );
                    pieces.push(p);
                }
            };
            // Whether an output holds entries (a key was kept since the
            // last cut), and its last key.
            let mut open = false;
            let mut last: Option<Vec<u8>> = None;
            for k in &keys {
                loop {
                    let l = if open { last.as_deref() } else { None };
                    match sec
                        .step(l, Some(k))
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"))
                    {
                        Step::Done(_) => break,
                        Step::Cut(c) => {
                            take(&mut sec, c.as_deref());
                            open = false;
                        }
                    }
                }
                if open && rng.chance(1, 6) {
                    // The size rule's cut at `k`.
                    take(&mut sec, Some(k));
                    open = false;
                }
                if rng.chance(3, 4) {
                    open = true;
                }
                last = Some(k.clone());
            }
            loop {
                let l = if open { last.as_deref() } else { None };
                match sec.step(l, None).unwrap_or_else(|e| panic!("{ctx}: {e}")) {
                    Step::Done(_) => break,
                    Step::Cut(c) => {
                        take(&mut sec, c.as_deref());
                        open = false;
                    }
                }
            }
            take(&mut sec, None);
            // Every fragment is carried: the pieces' union is the list.
            let frags: usize = pieces.iter().map(|p| p.len()).sum();
            assert!(frags >= list.len(), "{ctx}: {frags} pieces' fragments");
        }
    }

    /// Every piece [`Sections`] takes, at random cuts (user keys, list starts,
    /// keys of `MAX_KEY_LEN`) and caps (tiny, and past the whole list), writes
    /// a section whose pages are within [`section_pages_bound`]: the page
    /// buffer the carry's admission leaves free.
    #[test]
    fn every_section_within_section_pages_bound() {
        let ledger = ledger();
        for seed in 0..2000u64 {
            let mut rng = SimRng::new(seed);
            let list = Arc::new(random_list(&mut rng));
            let cap = if rng.chance(1, 2) {
                12 + rng.below(400)
            } else {
                1 << 30
            };
            let mut keys: Vec<Vec<u8>> = (0..rng.below(40))
                .map(|_| {
                    if rng.chance(1, 4) && !list.is_empty() {
                        let i = rng.below(list.len() as u64) as usize;
                        list.start(i).to_vec()
                    } else if rng.chance(1, 5) {
                        (0..MAX_KEY_LEN)
                            .map(|_| b'a' + rng.below(4) as u8)
                            .collect()
                    } else {
                        let len = 1 + rng.below(24) as usize;
                        (0..len).map(|_| b'a' + rng.below(4) as u8).collect()
                    }
                })
                .collect();
            keys.sort();
            keys.dedup();
            let bound = section_pages_bound(&list, cap);
            let carry = Carry {
                list: Arc::clone(&list),
                gc: None,
                floors: 0,
                charge: CarryCharge::new(&ledger, None, 0, u64::MAX),
                piece_room: piece_bound(&list, cap),
            };
            let mut sec = Sections::new(carry, cap);
            let ctx = format!("seed {seed}, cap {cap}, {} fragments", list.len());
            let take = |sec: &mut Sections, c: Option<&[u8]>| {
                let p = sec.take(c).unwrap_or_else(|e| panic!("{ctx}: take: {e}"));
                if let Some(p) = p {
                    let pages = section_bytes(&p).div_ceil(SECTION_PAGE_STREAM) * PAGE_SIZE as u64;
                    assert!(
                        pages <= bound,
                        "{ctx}: a section of {pages} B of pages, past its bound {bound} B"
                    );
                }
            };
            let mut open = false;
            let mut last: Option<Vec<u8>> = None;
            for k in &keys {
                loop {
                    let l = if open { last.as_deref() } else { None };
                    match sec
                        .step(l, Some(k))
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"))
                    {
                        Step::Done(_) => break,
                        Step::Cut(c) => {
                            take(&mut sec, c.as_deref());
                            open = false;
                        }
                    }
                }
                if open && rng.chance(1, 6) {
                    take(&mut sec, Some(k));
                    open = false;
                }
                if rng.chance(3, 4) {
                    open = true;
                }
                last = Some(k.clone());
            }
            loop {
                let l = if open { last.as_deref() } else { None };
                match sec.step(l, None).unwrap_or_else(|e| panic!("{ctx}: {e}")) {
                    Step::Done(_) => break,
                    Step::Cut(c) => {
                        take(&mut sec, c.as_deref());
                        open = false;
                    }
                }
            }
            take(&mut sec, None);
        }
    }

    /// A growth that leaves `free` bytes is refused when the background part
    /// would not leave them, and changes nothing then; on success the lowered
    /// limit stays for later growths.
    #[test]
    fn try_grow_leaving_keeps_the_page_buffer_free() {
        let l = Arc::new(Ledger::new(Limits {
            budget: 1 << 40,
            memtables: 1 << 30,
            block_cache: 1 << 30,
            background: 10 * MB,
            metadata: 1 << 30,
        }));
        // No borrow: everything from the background share, 8 MB usable.
        let mut c = CarryCharge::new(&l, None, 2 * MB, 0);
        assert!(!c.try_grow_leaving(5 * MB, 4 * MB), "5 + 4 > 8");
        assert_eq!((c.bytes(), c.bg_limit), (0, 8 * MB), "nothing changed");
        assert!(c.try_grow_leaving(4 * MB, 4 * MB), "4 + 4 <= 8");
        assert_eq!(c.bg_limit, 4 * MB, "the pages stay free");
        assert!(!c.try_grow(5 * MB), "a later growth leaves them too");
        assert_eq!(c.bytes(), 4 * MB);
    }
}
