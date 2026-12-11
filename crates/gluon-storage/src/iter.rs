//! Merging iteration over memtables and tables (slice 005, m0-plan §P5).
//!
//! A [`MergingIter`] merges sorted sources (memtables, single tables, and
//! levels of non-overlapping tables) into one stream in internal order:
//! user key ascending, then seq descending. Scans ([`scan`]) and compaction
//! both read through it; a scan then keeps, per user key, the newest version
//! at or below its snapshot and skips tombstones.
//!
//! The merge picks the smallest head by a linear pass over the sources. M0
//! has few sources per read (the memtables, the L0 tables and one per
//! deeper level), so a heap would not pay for itself yet. On equal internal
//! keys, which seqs being unique rules out, the earlier source (the newer
//! one, by construction) comes first.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use crate::block::Entry;
use crate::db::TableHandle;
use crate::error::Result;
use crate::key::{Kind, Seq, cmp_internal};
use crate::memtable::{MemRange, Memtable};
use crate::table::TableIter;

/// One run of entries in internal order.
pub(crate) enum Source {
    /// A memtable, streamed from its range iterator.
    Mem(MemSource),
    /// One table.
    Table(TableIter),
    /// A level of non-overlapping tables sorted by key, read one at a time.
    Level(LevelIter),
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Mem(_) => f.write_str("Source::Mem"),
            Source::Table(_) => f.write_str("Source::Table"),
            Source::Level(l) => write!(f, "Source::Level({} tables)", l.tables.len()),
        }
    }
}

impl Source {
    /// A memtable source, positioned at the memtable's first entry. It
    /// reads nothing until the first `next`, so a seek right after costs
    /// only the seek.
    pub(crate) fn mem(mem: &Arc<Memtable>) -> Source {
        Source::Mem(MemSource {
            it: mem.range(b""),
            mem: Arc::clone(mem),
        })
    }

    /// A source over one level of non-overlapping tables sorted by key.
    /// Its table iterators fill the block cache if `fill` (user scans) and
    /// only probe it otherwise (compaction).
    pub(crate) fn level(tables: Vec<Arc<TableHandle>>, fill: bool) -> Source {
        Source::Level(LevelIter {
            tables,
            fill,
            next: 0,
            cur: None,
        })
    }

    /// Positions the source so that `next` returns its first entry whose
    /// user key is `>= key`.
    fn seek(&mut self, key: &[u8]) -> Result<()> {
        match self {
            Source::Mem(m) => {
                // A fresh range iterator seeks in the skiplist; nothing
                // before `key` is read or copied.
                m.it = m.mem.range(key);
                Ok(())
            }
            Source::Table(t) => t.seek(key),
            Source::Level(l) => l.seek(key),
        }
    }

    fn next(&mut self) -> Result<Option<Entry>> {
        match self {
            Source::Mem(m) => Ok(m.it.next().map(|(key, seq, kind, value)| Entry {
                key,
                seq,
                kind,
                value,
            })),
            Source::Table(t) => t.next(),
            Source::Level(l) => l.next(),
        }
    }
}

/// A memtable source: the memtable, to seek in, and the range iterator
/// being read.
pub(crate) struct MemSource {
    mem: Arc<Memtable>,
    it: MemRange,
}

/// The tables of one level (L1+), sorted and non-overlapping, opened one
/// after the other.
pub(crate) struct LevelIter {
    tables: Vec<Arc<TableHandle>>,
    /// Whether the table iterators fill the block cache.
    fill: bool,
    /// Next table to open when the current one is exhausted.
    next: usize,
    cur: Option<TableIter>,
}

impl LevelIter {
    fn seek(&mut self, key: &[u8]) -> Result<()> {
        // The first table whose largest key is >= `key`: every earlier one
        // ends below it (fence search over table bounds).
        let i = self
            .tables
            .partition_point(|t| t.meta.largest.as_slice() < key);
        self.cur = None;
        self.next = i;
        if let Some(t) = self.tables.get(i) {
            let mut it = t.table.iter_with(self.fill);
            it.seek(key)?;
            self.cur = Some(it);
            self.next = i + 1;
        }
        Ok(())
    }

    fn next(&mut self) -> Result<Option<Entry>> {
        loop {
            if let Some(it) = self.cur.as_mut() {
                if let Some(e) = it.next()? {
                    return Ok(Some(e));
                }
                self.cur = None;
            }
            let Some(t) = self.tables.get(self.next) else {
                return Ok(None);
            };
            self.cur = Some(t.table.iter_with(self.fill));
            self.next += 1;
        }
    }
}

/// Merges sources into one stream in internal order.
#[derive(Debug)]
pub(crate) struct MergingIter {
    sources: Vec<Source>,
    /// The next entry of each source, `None` once it is exhausted.
    heads: Vec<Option<Entry>>,
}

impl MergingIter {
    /// Merges `sources`, listed newest first, from the first entry whose
    /// user key is `>= start` (from the beginning if `start` is `None`).
    pub(crate) fn new(mut sources: Vec<Source>, start: Option<&[u8]>) -> Result<Self> {
        let mut heads = Vec::with_capacity(sources.len());
        for s in &mut sources {
            if let Some(k) = start {
                s.seek(k)?;
            }
            heads.push(s.next()?);
        }
        Ok(MergingIter { sources, heads })
    }

    /// The next entry in internal order, or `None` at the end.
    pub(crate) fn next(&mut self) -> Result<Option<Entry>> {
        let mut best: Option<usize> = None;
        for (i, h) in self.heads.iter().enumerate() {
            let Some(e) = h else { continue };
            let better = match best.and_then(|b| self.heads[b].as_ref()) {
                None => true,
                Some(b) => cmp_internal(&e.key, e.seq, &b.key, b.seq) == Ordering::Less,
            };
            if better {
                best = Some(i);
            }
        }
        let Some(i) = best else {
            return Ok(None);
        };
        let next = self.sources[i].next()?;
        Ok(std::mem::replace(&mut self.heads[i], next))
    }
}

/// Live pairs with `start <= key < end` (no upper bound if `end` is `None`)
/// as of `snapshot`, in key order, at most `limit` of them: for each user
/// key the newest version with `seq <= snapshot`, skipped if a tombstone.
pub(crate) fn scan(
    sources: Vec<Source>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out = Vec::new();
    if limit == 0 || end.is_some_and(|e| e <= start) {
        return Ok(out);
    }
    let mut it = MergingIter::new(sources, Some(start))?;
    // The user key whose visible version has been decided.
    let mut done: Option<Vec<u8>> = None;
    while out.len() < limit {
        let Some(e) = it.next()? else { break };
        if end.is_some_and(|end| e.key.as_slice() >= end) {
            break;
        }
        if e.seq > snapshot || done.as_deref() == Some(e.key.as_slice()) {
            continue;
        }
        match e.kind {
            Kind::Value => {
                done = Some(e.key.clone());
                out.push((e.key, e.value));
            }
            Kind::Tombstone => done = Some(e.key),
        }
    }
    Ok(out)
}

/// One source for [`scan_sources`]. Test hook (slice 019); not API.
#[doc(hidden)]
#[derive(Debug)]
pub enum ScanSource {
    /// A memtable, read as a user scan reads it.
    Mem(Arc<Memtable>),
    /// One table (an L0 table), read as a user scan reads it.
    Table(Arc<crate::table::Table>),
    /// One level: non-overlapping tables sorted by key, each with the
    /// metadata its builder returned.
    Level(Vec<(crate::table::TableMeta, Arc<crate::table::Table>)>),
}

/// [`scan`] over `sources`, listed newest first, with the merge's key
/// comparisons made through `kernels`. Test hook (slice 019): it lets the
/// tests build any mix of sources and force a SIMD level. Results must
/// equal `Db::scan`'s for the same sources and must not depend on
/// `kernels`. Not API.
#[doc(hidden)]
pub fn scan_sources(
    sources: Vec<ScanSource>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    kernels: &'static gluon_simd::Kernels,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let _ = (sources, snapshot, start, end, limit, kernels);
    todo!("slice 019: scan over explicit sources at a chosen SIMD level")
}
