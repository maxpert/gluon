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

use crate::budget::{self, Charge, Ledger};
use crate::db::{TableHandle, Version, alloc_shared};
use crate::error::Result;
use crate::fs::Fs;
use crate::iter::{MergingIter, ReadSet};
use crate::key::{Kind, Seq};
use crate::manifest::{Identity, TableMeta};
use crate::table::table_path;
use crate::table_cache::TableCache;
use crate::table2::{
    BuildCharge, FileSink, ObjectIdentity, PAGE_SIZE, Table2Builder, Table2Meta, Table2Options,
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
/// `[smallest, largest]`.
fn overlapping(
    level: &[Arc<TableHandle>],
    smallest: &[u8],
    largest: &[u8],
) -> Vec<Arc<TableHandle>> {
    level
        .iter()
        .filter(|t| t.meta.largest.as_slice() >= smallest && t.meta.smallest.as_slice() <= largest)
        .cloned()
        .collect()
}

/// The key range covered by `tables`, which must not be empty.
fn key_range(tables: &[Arc<TableHandle>]) -> Option<(Vec<u8>, Vec<u8>)> {
    let smallest = tables.iter().map(|t| &t.meta.smallest).min()?;
    let largest = tables.iter().map(|t| &t.meta.largest).max()?;
    Some((smallest.clone(), largest.clone()))
}

/// Every L0 table, and the L1 tables they overlap; `None` if L0 is empty.
pub(crate) fn pick_l0(v: &Version) -> Option<Pick> {
    let upper = v.levels.first()?.clone();
    let (lo, hi) = key_range(&upper)?;
    let lower = v
        .levels
        .get(1)
        .map(|l| overlapping(l, &lo, &hi))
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
/// shallowest level over its target size. `pointers[n]` is the largest key
/// of the last table compacted out of level n; the next pick at that level
/// is the first table after it, wrapping around.
pub(crate) fn pick_triggered(
    v: &Version,
    l0_trigger: usize,
    base: u64,
    multiplier: u64,
    pointers: &[Vec<u8>],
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
            Some(p) => tables
                .iter()
                .position(|t| t.meta.smallest.as_slice() > p.as_slice())
                .unwrap_or(0),
            None => 0,
        };
        let upper = vec![Arc::clone(&tables[i])];
        let lower = v
            .levels
            .get(level + 1)
            .map(|l| overlapping(l, &tables[i].meta.smallest, &tables[i].meta.largest))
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

    /// The manifest record of the finished table.
    fn record(id: ObjectIdentity, (sink, meta): (FileSink, Table2Meta)) -> Result<TableMeta> {
        drop(sink);
        let f = meta.footer;
        Ok(TableMeta {
            number: id.object_id,
            size: u64::from(meta.pages) * PAGE_SIZE as u64,
            smallest: f.smallest,
            largest: f.largest,
            min_seq: f.min_seq,
            max_seq: f.max_seq,
            entries: f.entries,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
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
}

/// Merges the inputs of `pick` and writes the outputs (table v2, slice
/// 040), each synced (the directory is not). Output numbers come from the
/// store's shared counter `next_file`; this runs under no engine lock
/// (slice 018). Returns the outputs' manifest records in key order, each
/// with its nonce (slice 039: one `Fs::nonce` draw per output, taken when
/// the output is created); empty if every entry was dropped.
///
/// On `Err` some outputs may exist on disk; no manifest references them,
/// so the next open deletes them.
pub(crate) fn run(job: &Job<'_>, pick: &Pick, next_file: &AtomicU64) -> Result<Vec<TableMeta>> {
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

    let mut outputs = Vec::new();
    // The output being written and its estimated size.
    let mut out: Option<(Output, u64)> = None;
    // The current user key, in a buffer reused from key to key: the merge
    // lends each entry, and only kept ones are copied (into the output).
    let mut cur_key: Vec<u8> = Vec::new();
    let mut started = false;
    // Whether the current user key has no version in `out` yet.
    let mut new_key = true;
    let mut rule = DropRule::new(job.oldest, job.bottom);
    let key_limit = budget::output_key_limit(job.table_bytes);
    while let Some(w) = it.current() {
        let s = it.source(w);
        let (key, seq, kind, value) = (s.key(), s.seq(), s.kind(), s.value());
        if !started || cur_key.as_slice() != key {
            // A user-key boundary: the only place an output may be cut.
            if out
                .as_ref()
                .is_some_and(|(b, size)| *size >= job.table_bytes || b.keys() >= key_limit)
                && let Some((b, _)) = out.take()
            {
                outputs.push(b.finish()?);
            }
            cur_key.clear();
            cur_key.extend_from_slice(key);
            started = true;
            new_key = true;
            rule.next_key();
        }
        if rule.keep(seq, kind) {
            let (b, size) = match out.as_mut() {
                Some(o) => o,
                None => {
                    let n = alloc_shared(next_file)?;
                    let b = Output::create(
                        job.fs,
                        job.dir,
                        n,
                        &job.identity,
                        job.table_opts,
                        job.tables.ledger(),
                    )?;
                    new_key = true;
                    out.insert((b, 0))
                }
            };
            b.add(key, seq, kind, value, new_key)?;
            new_key = false;
            *size = size
                .saturating_add(key.len() as u64)
                .saturating_add(value.len() as u64)
                .saturating_add(ENTRY_OVERHEAD);
        }
        it.advance()?;
    }
    if let Some((b, _)) = out {
        outputs.push(b.finish()?);
    }
    Ok(outputs)
}
