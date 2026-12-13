//! Merging iteration over memtables and tables (slice 005, m0-plan §P5;
//! slice 019).
//!
//! A [`MergingIter`] merges sorted sources (memtables, single tables, and
//! levels of non-overlapping tables) into one stream in internal order:
//! user key ascending, then seq descending. Scans ([`scan`]) and compaction
//! both read through it; a scan then keeps, per user key, the newest version
//! at or below its snapshot and skips tombstones.
//!
//! - **Lending sources (slice 019).** A source does not hand out owned
//!   entries. It steps ([`Source::advance`]) and lends its current entry:
//!   the user key from a buffer the source owns and reuses (a table
//!   iterator decodes the key into it; a memtable cursor copies a refill's
//!   entries into flat buffers), the value straight from the cached block
//!   or the memtable cursor's buffer. A scan copies only the pairs it
//!   returns; hidden, shadowed and deleted entries are passed over in
//!   place, and nothing is allocated per entry.
//! - **Prefix-keyed selection.** The merge keeps one [`Head`] per source:
//!   its current key's 8-byte big-endian prefix ([`key_prefix`]), the key's
//!   length and the seq. Two heads compare by prefix first; on a tie, by
//!   the length if either key is at most 8 bytes long, else by the key
//!   bytes from byte 8 on through `Kernels::mismatch`; then by seq,
//!   descending. That is exactly `cmp_internal` (see
//!   `memtable::cmp_prefixed` for why). Equal internal keys, which unique
//!   seqs rule out, go to the earlier (newer) source.
//! - **Selection structure.** A loser tree: after a step, only the
//!   stepped source's path to the root is replayed. Up to
//!   [`LINEAR_MAX_SOURCES`] sources (measured: 1) a linear pass over the
//!   heads instead. Both pick the least head under the same total order,
//!   so they agree exactly.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::block::Entry;
use crate::db::TableHandle;
use crate::error::Result;
use crate::key::{Kind, Seq};
use crate::memtable::{MemRange, Memtable, key_prefix};
use crate::table::TableIter;

/// Bytes of a key its head's prefix holds.
const PREFIX_LEN: usize = 8;

/// Most sources merged by a linear pass over the heads; with more, the
/// merge uses a loser tree. Measured, the crossover is below 2: the tree
/// is never slower, so every merge of two or more sources uses it, and the
/// linear pass is left for a single source (where both are trivial) and
/// as the tree's oracle in the tests.
///
/// - **Microbenchmark** (`iter::tests::selection_crossover`, ignored; run
///   it with `--release --ignored --nocapture`): `k` interleaved
///   memtables, so the winner changes at every step, with keys that tie
///   on their 8-byte prefix (every compare goes on to `mismatch`) and keys
///   whose prefix decides. Apple M-series, NEON, a loaded machine; ns per
///   merged entry, linear / tree. Prefix ties: k = 2: 98 / 90, 3: 118 /
///   99, 4: 116 / 94, 5: 127 / 91, 8: 172 / 98, 12: 229 / 116, 16: 289 /
///   113. Prefix decides: k = 2: 75 / 68, 3: 77 / 70, 4: 81 / 68, 5: 86 /
///   73, 8: 90 / 75, 12: 98 / 78, 16: 112 / 77.
/// - **End to end** (`tests/scan_merge_bench.rs`, 1M keys, YCSB E scans):
///   ns per scan with the linear pass for up to 5 sources against the
///   tree: 3 sources 8,366 / 7,976, 4: 10,115 / 8,954, 5: 12,758 / 10,330.
///
/// The reason is not specific to this machine: a step of the linear pass
/// costs `k - 1` head compares and the tree's replay at most
/// `ceil(log2 k)`, which is equal at `k = 2` and fewer above, and a head
/// compare (a prefix tie, then an indirect `mismatch` call) costs more
/// than the replay's bookkeeping.
pub(crate) const LINEAR_MAX_SOURCES: usize = 1;

/// One run of entries in internal order.
pub(crate) enum Source {
    /// A memtable, streamed from its range cursor.
    Mem(MemRange),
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
    /// A memtable source, positioned before the memtable's first entry. It
    /// reads nothing until the first step, so a seek right after costs
    /// only the seek.
    pub(crate) fn mem(mem: &Arc<Memtable>) -> Source {
        Source::Mem(mem.range(b""))
    }

    /// A source over one level of non-overlapping tables sorted by key.
    /// Its table iterators fill the block cache if `fill` (user scans) and
    /// only probe it otherwise (compaction).
    pub(crate) fn level(tables: Vec<Arc<TableHandle>>, fill: bool) -> Source {
        Source::Level(LevelIter {
            tables,
            fill,
            next: 0,
            it: None,
            live: false,
        })
    }

    /// Positions the source so that the next step reaches its first entry
    /// whose user key is `>= key`. No entry is current until then.
    fn seek(&mut self, key: &[u8]) -> Result<()> {
        match self {
            Source::Mem(m) => {
                // The cursor seeks in the skiplist on its next refill;
                // nothing before `key` is read or copied.
                m.seek(key);
                Ok(())
            }
            Source::Table(t) => t.seek(key),
            Source::Level(l) => l.seek(key),
        }
    }

    /// Steps to the next entry; `Ok(false)` at the end.
    #[inline]
    fn advance(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m) => Ok(m.advance()),
            Source::Table(t) => t.advance(),
            Source::Level(l) => l.advance(),
        }
    }

    /// Steps past every remaining version of the current user key, to the
    /// first entry with a larger one; `Ok(false)` at the end.
    fn skip_user_key(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m) => Ok(m.skip_user_key()),
            Source::Table(t) => t.skip_user_key(),
            Source::Level(l) => l.skip_user_key(),
        }
    }

    /// The current entry's user key, valid until the next step.
    #[inline]
    fn key(&self) -> &[u8] {
        match self {
            Source::Mem(m) => m.key(),
            Source::Table(t) => t.key(),
            Source::Level(l) => l.it.as_ref().filter(|_| l.live).map_or(&[], |t| t.key()),
        }
    }

    /// [`key_prefix`] of the current entry's user key.
    #[inline]
    fn prefix(&self) -> u64 {
        match self {
            // Kept from the skiplist node; not recomputed.
            Source::Mem(m) => m.prefix(),
            _ => key_prefix(self.key()),
        }
    }

    /// The current entry's seq.
    #[inline]
    fn seq(&self) -> Seq {
        match self {
            Source::Mem(m) => m.seq(),
            Source::Table(t) => t.seq(),
            Source::Level(l) => l.it.as_ref().map_or(0, |t| t.seq()),
        }
    }

    /// The current entry's kind.
    #[inline]
    fn kind(&self) -> Kind {
        match self {
            Source::Mem(m) => m.kind(),
            Source::Table(t) => t.kind(),
            Source::Level(l) => l.it.as_ref().map_or(Kind::Value, |t| t.kind()),
        }
    }

    /// The current entry's value, valid until the next step.
    #[inline]
    fn value(&self) -> &[u8] {
        match self {
            Source::Mem(m) => m.value(),
            Source::Table(t) => t.value(),
            Source::Level(l) => l.it.as_ref().filter(|_| l.live).map_or(&[], |t| t.value()),
        }
    }
}

/// The tables of one level (L1+), sorted and non-overlapping, read one
/// after the other through one table iterator, whose buffers carry over
/// from table to table.
pub(crate) struct LevelIter {
    tables: Vec<Arc<TableHandle>>,
    /// Whether the table iterator fills the block cache.
    fill: bool,
    /// Next table to open when the current one is exhausted.
    next: usize,
    /// The table iterator; kept once made, for its buffers.
    it: Option<TableIter>,
    /// Whether `it` is positioned in table `next - 1` and may have more.
    live: bool,
}

impl LevelIter {
    /// Points the iterator at table `i`, before its first entry, loading
    /// the table through the table cache if it is not (slice 029).
    fn open(&mut self, i: usize) -> Result<Option<&mut TableIter>> {
        let Some(t) = self.tables.get(i) else {
            return Ok(None);
        };
        let table = t.table()?;
        match &mut self.it {
            Some(it) => it.reset(&table),
            None => self.it = Some(table.iter_with(self.fill)),
        }
        self.next = i + 1;
        self.live = true;
        Ok(self.it.as_mut())
    }

    fn seek(&mut self, key: &[u8]) -> Result<()> {
        // The first table whose largest key is >= `key`: every earlier one
        // ends below it (fence search over table bounds).
        let i = self
            .tables
            .partition_point(|t| t.meta.largest.as_slice() < key);
        self.live = false;
        self.next = i;
        if let Some(it) = self.open(i)? {
            it.seek(key)?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<bool> {
        loop {
            if self.live
                && let Some(it) = self.it.as_mut()
            {
                if it.advance()? {
                    return Ok(true);
                }
                self.live = false;
            }
            if self.open(self.next)?.is_none() {
                return Ok(false);
            }
        }
    }

    /// As [`TableIter::skip_user_key`], across the level's tables. The
    /// table iterator compares each key with the one before it, which
    /// carries over when it moves to the next table, so this holds even if
    /// a user key were split between two tables (compaction never splits
    /// one).
    fn skip_user_key(&mut self) -> Result<bool> {
        if !self.live {
            return self.advance();
        }
        loop {
            if !self.advance()? {
                return Ok(false);
            }
            if !self.it.as_ref().is_some_and(TableIter::same_key_as_prev) {
                return Ok(true);
            }
        }
    }
}

/// What the merge keeps of a source's current entry: enough to order most
/// pairs of heads without touching the key bytes.
#[derive(Debug, Clone, Copy)]
struct Head {
    /// [`key_prefix`] of the user key.
    prefix: u64,
    /// Length of the user key.
    len: usize,
    seq: Seq,
    /// False once the source is exhausted.
    live: bool,
}

impl Head {
    const DONE: Head = Head {
        prefix: u64::MAX,
        len: 0,
        seq: 0,
        live: false,
    };

    fn of(s: &Source, live: bool) -> Head {
        if !live {
            return Head::DONE;
        }
        Head {
            prefix: s.prefix(),
            len: s.key().len(),
            seq: s.seq(),
            live: true,
        }
    }
}

/// Merges sources into one stream in internal order.
pub(crate) struct MergingIter {
    sources: Vec<Source>,
    /// One per source.
    heads: Vec<Head>,
    kernels: &'static Kernels,
    /// Whether selection uses the loser tree (else a linear pass).
    use_tree: bool,
    /// The loser tree, in heap layout over `k` leaves: `tree[0]` is the
    /// winner, `tree[p]` for `1 <= p < k` the loser at internal node `p`;
    /// leaf `i` sits at position `k + i`. Then, at `k..3k`, scratch for
    /// rebuilding it: the winner at each position (one allocation for
    /// both). Empty in linear mode.
    tree: Vec<usize>,
    /// The source holding the least head, if any is live.
    winner: Option<usize>,
}

impl fmt::Debug for MergingIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MergingIter")
            .field("sources", &self.sources)
            .field("use_tree", &self.use_tree)
            .field("winner", &self.winner)
            .finish()
    }
}

impl MergingIter {
    /// Merges `sources`, listed newest first, from the first entry whose
    /// user key is `>= start` (from the beginning if `start` is `None`).
    pub(crate) fn new(sources: Vec<Source>, start: Option<&[u8]>) -> Result<Self> {
        Self::with_kernels(sources, start, gluon_simd::kernels())
    }

    /// As [`MergingIter::new`], comparing keys through `kernels`.
    pub(crate) fn with_kernels(
        sources: Vec<Source>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let tree = sources.len() > LINEAR_MAX_SOURCES;
        Self::with_selection(sources, start, kernels, tree)
    }

    /// As [`MergingIter::with_kernels`], with the selection structure
    /// forced: the loser tree if `tree`, else the linear pass.
    fn with_selection(
        mut sources: Vec<Source>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
        tree: bool,
    ) -> Result<Self> {
        let mut heads = Vec::with_capacity(sources.len());
        for s in &mut sources {
            if let Some(k) = start {
                s.seek(k)?;
            }
            let live = s.advance()?;
            heads.push(Head::of(s, live));
        }
        let k = sources.len();
        let mut it = MergingIter {
            sources,
            heads,
            kernels,
            use_tree: tree,
            tree: if tree { vec![0; 3 * k] } else { Vec::new() },
            winner: None,
        };
        it.rebuild();
        Ok(it)
    }

    /// Whether source `a`'s head sorts before source `b`'s: internal order,
    /// exhausted sources last, and the lower index first on a full tie. A
    /// strict total order, so the linear pass and the tree agree.
    #[inline]
    fn less(&self, a: usize, b: usize) -> bool {
        let (ha, hb) = (self.heads[a], self.heads[b]);
        if !(ha.live && hb.live) {
            return if ha.live == hb.live { a < b } else { ha.live };
        }
        if ha.prefix != hb.prefix {
            return ha.prefix < hb.prefix;
        }
        let keys = if ha.len > PREFIX_LEN && hb.len > PREFIX_LEN {
            // Bytes 0..8 are equal; compare from byte 8.
            let ka = self.sources[a].key().get(PREFIX_LEN..).unwrap_or_default();
            let kb = self.sources[b].key().get(PREFIX_LEN..).unwrap_or_default();
            let m = self.kernels.mismatch(ka, kb);
            match (ka.get(m), kb.get(m)) {
                (Some(x), Some(y)) if x != y => x.cmp(y),
                _ => ka.len().cmp(&kb.len()),
            }
        } else {
            // The shorter key (at most 8 bytes, all real bytes in the
            // prefix) is a prefix of the other, or equal to it.
            ha.len.cmp(&hb.len)
        };
        match keys.then(hb.seq.cmp(&ha.seq)) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => a < b,
        }
    }

    /// Whether the live heads of `a` and `b` have equal user keys.
    #[inline]
    fn same_user_key(&self, a: usize, b: usize) -> bool {
        let (ha, hb) = (self.heads[a], self.heads[b]);
        ha.live
            && hb.live
            && ha.prefix == hb.prefix
            && ha.len == hb.len
            && (ha.len <= PREFIX_LEN || self.sources[a].key() == self.sources[b].key())
    }

    /// The least live head by a linear pass.
    fn select_linear(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for i in 0..self.heads.len() {
            if !self.heads[i].live {
                continue;
            }
            best = match best {
                Some(b) if !self.less(i, b) => Some(b),
                _ => Some(i),
            };
        }
        best
    }

    /// Recomputes the winner from every head: a linear pass, or a full
    /// rebuild of the tree.
    fn rebuild(&mut self) {
        if !self.use_tree {
            self.winner = self.select_linear();
            return;
        }
        let k = self.heads.len();
        if k == 0 {
            self.winner = None;
            return;
        }
        // Winner at position `pos` of the tree: `self.tree[k + pos]`.
        for i in 0..k {
            self.tree[2 * k + i] = i;
        }
        for p in (1..k).rev() {
            let (a, b) = (self.tree[k + 2 * p], self.tree[k + 2 * p + 1]);
            let (w, l) = if self.less(a, b) { (a, b) } else { (b, a) };
            self.tree[k + p] = w;
            self.tree[p] = l;
        }
        self.tree[0] = if k == 1 { 0 } else { self.tree[k + 1] };
        self.set_tree_winner();
    }

    /// Replays the path from source `i`'s leaf to the root after `i`, the
    /// winner, changed: one compare per level.
    fn replay(&mut self, i: usize) {
        if !self.use_tree {
            self.winner = self.select_linear();
            return;
        }
        let k = self.heads.len();
        let mut w = i;
        let mut p = (k + i) / 2;
        while p >= 1 {
            let l = self.tree[p];
            if self.less(l, w) {
                self.tree[p] = w;
                w = l;
            }
            p /= 2;
        }
        self.tree[0] = w;
        self.set_tree_winner();
    }

    fn set_tree_winner(&mut self) {
        let w = self.tree[0];
        self.winner = self.heads.get(w).is_some_and(|h| h.live).then_some(w);
    }

    /// The source holding the least entry, or `None` at the end. Its
    /// entry is read through [`MergingIter::source`].
    #[inline]
    pub(crate) fn current(&self) -> Option<usize> {
        self.winner
    }

    /// Source `i`, to read its current entry.
    #[inline]
    fn source(&self, i: usize) -> &Source {
        &self.sources[i]
    }

    /// Steps the winning source past its entry.
    pub(crate) fn advance(&mut self) -> Result<()> {
        let Some(w) = self.winner else {
            return Ok(());
        };
        let live = self.sources[w].advance()?;
        self.heads[w] = Head::of(&self.sources[w], live);
        self.replay(w);
        Ok(())
    }

    /// Steps every source past every version of the winner's user key.
    /// Those versions are all at the front: the winner is the newest of
    /// them, and every other source's are at its head. Nothing is copied:
    /// the other sources are compared with the winner's key while it is
    /// still current, then the winner skips its own by comparing each key
    /// with the one before it.
    pub(crate) fn skip_user_key(&mut self) -> Result<()> {
        let Some(w) = self.winner else {
            return Ok(());
        };
        let mut others = false;
        for j in 0..self.sources.len() {
            if j != w && self.same_user_key(j, w) {
                let live = self.sources[j].skip_user_key()?;
                self.heads[j] = Head::of(&self.sources[j], live);
                others = true;
            }
        }
        let live = self.sources[w].skip_user_key()?;
        self.heads[w] = Head::of(&self.sources[w], live);
        if others {
            // A loser tree replays only the winner's path.
            self.rebuild();
        } else {
            self.replay(w);
        }
        Ok(())
    }

    /// The next entry in internal order, copied out, or `None` at the end.
    /// For compaction, which writes every entry it keeps.
    pub(crate) fn next(&mut self) -> Result<Option<Entry>> {
        let Some(w) = self.winner else {
            return Ok(None);
        };
        let s = &self.sources[w];
        let e = Entry {
            key: s.key().to_vec(),
            seq: s.seq(),
            kind: s.kind(),
            value: s.value().to_vec(),
        };
        self.advance()?;
        Ok(Some(e))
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
    scan_with(sources, snapshot, start, end, limit, gluon_simd::kernels())
}

/// What a scan does with the merge's current entry.
enum Step {
    /// Hidden: newer than the snapshot, or an older version of the key
    /// just returned.
    Pass,
    /// The visible version is a value: return it.
    Take,
    /// The visible version is a tombstone: drop the key.
    Drop,
}

/// [`scan`], comparing keys through `kernels`.
///
/// Only returned pairs are copied. Versions of the key last returned are
/// recognised by comparing with the result's last key; a visible tombstone
/// makes the merge skip its key in every source in place
/// ([`MergingIter::skip_user_key`]), so no key is kept aside.
fn scan_with(
    sources: Vec<Source>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    kernels: &'static Kernels,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    if limit == 0 || end.is_some_and(|e| e <= start) {
        return Ok(out);
    }
    let mut it = MergingIter::with_kernels(sources, Some(start), kernels)?;
    while out.len() < limit {
        let Some(w) = it.current() else { break };
        let s = it.source(w);
        let key = s.key();
        if end.is_some_and(|end| key >= end) {
            break;
        }
        let step = if s.seq() > snapshot || out.last().is_some_and(|(k, _)| k.as_slice() == key) {
            Step::Pass
        } else {
            match s.kind() {
                Kind::Value => {
                    out.push((key.to_vec(), s.value().to_vec()));
                    Step::Take
                }
                Kind::Tombstone => Step::Drop,
            }
        };
        match step {
            Step::Pass | Step::Take => it.advance()?,
            Step::Drop => it.skip_user_key()?,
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
    let sources = sources
        .into_iter()
        .map(|s| match s {
            ScanSource::Mem(m) => Source::mem(&m),
            // User scans fill the block cache, as `Db::scan`'s sources do.
            ScanSource::Table(t) => Source::Table(t.iter_with(true)),
            ScanSource::Level(ts) => Source::level(
                ts.into_iter()
                    .map(|(m, table)| {
                        // The level reads only `largest`; the rest is
                        // carried over as the engine records it.
                        let meta = crate::manifest::TableMeta {
                            number: m.number,
                            size: m.size,
                            smallest: m.smallest,
                            largest: m.largest,
                            min_seq: m.min_seq,
                            max_seq: m.max_seq,
                            entries: m.entries,
                            // Slice 039: a scan over bare tables has no
                            // manifest record, so no nonce or origin.
                            nonce: 0,
                            store_uuid: [0; 16],
                            origin_shard: 0,
                        };
                        TableHandle::fixed(meta, table)
                    })
                    .collect(),
                true,
            ),
        })
        .collect();
    scan_with(sources, snapshot, start, end, limit, kernels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimRng;
    use crate::key::cmp_internal;

    /// `k` memtables holding `n` keys between them; key `i` goes to
    /// memtable `i % k`, so the merge changes source at every step.
    fn interleaved(k: usize, n: usize, versions: usize) -> Vec<Arc<Memtable>> {
        interleaved_keys(k, n, versions, |i| format!("user{i:012}").into_bytes())
    }

    /// As [`interleaved`], with key `i` given by `key(i)`.
    fn interleaved_keys(
        k: usize,
        n: usize,
        versions: usize,
        key: impl Fn(usize) -> Vec<u8>,
    ) -> Vec<Arc<Memtable>> {
        let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
        let mut seq = 0;
        for v in 0..versions {
            for i in 0..n {
                seq += 1;
                mems[(i + v) % k].insert(&key(i * 7919 % n), seq, Kind::Value, b"v");
            }
        }
        mems
    }

    fn merge_all(mems: &[Arc<Memtable>], tree: bool, kernels: &'static Kernels) -> Vec<Entry> {
        let sources = mems.iter().map(Source::mem).collect();
        let mut it = MergingIter::with_selection(sources, None, kernels, tree).unwrap();
        let mut out = Vec::new();
        while let Some(e) = it.next().unwrap() {
            out.push(e);
        }
        out
    }

    /// The linear pass and the loser tree give the same stream, in
    /// internal order, for every source count around the crossover, at
    /// every SIMD level, over keys that tie on their prefix.
    #[test]
    fn linear_and_tree_selection_agree() {
        let mut rng = SimRng::new(19);
        for k in 1..=13 {
            let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
            for seq in 1..=400u64 {
                let mut key = b"abcdefg".to_vec();
                for _ in 0..rng.below(4) {
                    key.push([0u8, 1, 0xFF][rng.below(3) as usize]);
                }
                let kind = if rng.chance(1, 4) {
                    Kind::Tombstone
                } else {
                    Kind::Value
                };
                mems[rng.below(k as u64) as usize].insert(&key, seq, kind, &seq.to_le_bytes());
            }
            for level in gluon_simd::SimdLevel::available() {
                let kernels = Kernels::for_level(level).unwrap();
                let lin = merge_all(&mems, false, kernels);
                let tree = merge_all(&mems, true, kernels);
                assert_eq!(lin.len(), 400, "k {k}");
                assert_eq!(lin, tree, "k {k}, {}", level.name());
                for w in lin.windows(2) {
                    assert_eq!(
                        cmp_internal(&w[0].key, w[0].seq, &w[1].key, w[1].seq),
                        Ordering::Less,
                        "k {k}"
                    );
                }
            }
        }
    }

    /// Skipping a user key drains it from every source, in either mode.
    #[test]
    fn skip_user_key_drains_every_source() {
        for tree in [false, true] {
            let mems = interleaved(6, 50, 3);
            let sources = mems.iter().map(Source::mem).collect();
            let mut it =
                MergingIter::with_selection(sources, None, gluon_simd::kernels(), tree).unwrap();
            let mut keys = Vec::new();
            while let Some(w) = it.current() {
                keys.push(it.source(w).key().to_vec());
                it.skip_user_key().unwrap();
            }
            let mut want: Vec<Vec<u8>> = (0..50)
                .map(|i| format!("user{i:012}").into_bytes())
                .collect();
            want.sort();
            assert_eq!(keys, want, "tree {tree}");
        }
    }

    /// A level's iterator skips a user key's versions even across a table
    /// boundary (compaction never splits a key, but the skip does not
    /// rely on it), keeping its key buffers from table to table; and a
    /// scan over it hides every version below a tombstone.
    #[test]
    fn level_skip_crosses_tables() {
        use crate::fs::{Fs, SimFs};
        use crate::table::{Table, TableBuilder, TableOptions, table_path};
        use std::path::Path;

        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("db")).unwrap();
        let tables: [&[(&[u8], Seq, Kind)]; 2] = [
            &[
                (b"a", 9, Kind::Value),
                (b"k", 8, Kind::Tombstone),
                (b"k", 7, Kind::Value),
            ],
            &[
                (b"k", 6, Kind::Value),
                (b"k", 5, Kind::Value),
                (b"z", 4, Kind::Value),
            ],
        ];
        let handles: Vec<Arc<TableHandle>> = tables
            .iter()
            .enumerate()
            .map(|(n, entries)| {
                let number = n as u64 + 1;
                let path = table_path(Path::new("db"), number);
                let mut b = TableBuilder::new(&fs, &path, number, TableOptions::default()).unwrap();
                for (k, seq, kind) in entries.iter() {
                    b.add(k, *seq, *kind, &seq.to_le_bytes()).unwrap();
                }
                let m = b.finish().unwrap();
                let meta = crate::manifest::TableMeta {
                    number: m.number,
                    size: m.size,
                    smallest: m.smallest,
                    largest: m.largest,
                    min_seq: m.min_seq,
                    max_seq: m.max_seq,
                    entries: m.entries,
                    nonce: 0,
                    store_uuid: [0; 16],
                    origin_shard: 0,
                };
                let table = Table::open(&fs, &path, number).unwrap();
                TableHandle::fixed(meta, table)
            })
            .collect();

        let mut s = Source::level(handles.clone(), false);
        assert!(s.advance().unwrap());
        assert!(s.advance().unwrap());
        assert_eq!((s.key(), s.seq()), (&b"k"[..], 8));
        assert!(s.skip_user_key().unwrap());
        assert_eq!((s.key(), s.seq()), (&b"z"[..], 4));
        assert!(!s.skip_user_key().unwrap());

        let got = scan(vec![Source::level(handles, true)], 100, b"", None, 10).unwrap();
        assert_eq!(
            got,
            vec![
                (b"a".to_vec(), 9u64.to_le_bytes().to_vec()),
                (b"z".to_vec(), 4u64.to_le_bytes().to_vec())
            ]
        );
    }

    /// The measurement behind [`LINEAR_MAX_SOURCES`]: ns per merged entry
    /// for `k` interleaved sources, linear pass against loser tree.
    #[test]
    #[ignore = "measurement: run with --release --ignored --nocapture"]
    fn selection_crossover() {
        let n = 200_000;
        let kernels = gluon_simd::kernels();
        println!("selection crossover, simd {}", kernels.level().name());
        // Keys that tie on their 8-byte prefix (every compare goes on to
        // `mismatch`) and keys that differ in it (the prefix decides).
        type KeyFn = fn(usize) -> Vec<u8>;
        let shapes: [(&str, KeyFn); 2] = [
            ("prefix ties", |i| format!("user{i:012}").into_bytes()),
            ("prefix decides", |i| {
                let mut k = (i as u64).to_be_bytes().to_vec();
                k.extend_from_slice(b"user");
                k
            }),
        ];
        for (shape, key) in shapes {
            println!(" keys: {shape}");
            for k in [2usize, 3, 4, 5, 6, 8, 10, 12, 16] {
                let mems = interleaved_keys(k, n, 1, key);
                let mut best = [f64::MAX; 2];
                for _ in 0..5 {
                    for (m, tree) in [false, true].into_iter().enumerate() {
                        let t = std::time::Instant::now();
                        let sources = mems.iter().map(Source::mem).collect();
                        let mut it =
                            MergingIter::with_selection(sources, None, kernels, tree).unwrap();
                        let mut count = 0usize;
                        while let Some(w) = it.current() {
                            count += it.source(w).key().len();
                            it.advance().unwrap();
                        }
                        std::hint::black_box(count);
                        best[m] = best[m].min(t.elapsed().as_nanos() as f64 / n as f64);
                    }
                }
                println!(
                    "  k {k:2}: linear {:.1} ns/entry, tree {:.1} ns/entry",
                    best[0], best[1]
                );
            }
        }
    }
}
