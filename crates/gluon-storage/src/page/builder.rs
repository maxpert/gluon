//! The group builder (design 04 §1.4, §1.5, §5.1).
//!
//! The open key page keeps its keys back to back in one buffer and one
//! fixed-size record per entry, and its value heap. Its `cp_len` and the
//! sum of its key suffixes are kept up to date, so the derived layout with
//! one more entry (close rule 1) costs O(1) unless the entry shortens the
//! common prefix.
//!
//! The open group's key page slot is in the region already, and so are its
//! full run pages: a `RunValue` is copied by K13 into a one-page staging
//! buffer; each time the buffer fills, K1 hashes it (`rhash`, 4,096 bytes,
//! while it is in cache) and it is appended to the region with one copy.
//! No run page is zeroed first; at close only the last page's tail past
//! the run is zeroed. The key page is then written in its slot with the
//! kernels of slice 035: K10 builds each group's heads, K11 the `kend`,
//! `vend` and `rend` columns as prefix sums, K12 the seq column, K13 the
//! key heap and value heap, and K1 seals it (4,088 bytes). Every level
//! writes the same bytes.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use crate::coding::{SEED_FILE, xxh3};
use crate::error::Result;
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, Seq, key_hash, tag};

use super::canary::Canary;
use super::index::{KIND_INDEX_PAGE, PAGE_TYPE_INDEX};
use super::layout::*;
use super::{
    BuilderConfig, Cutoffs, DIR_ENTRIES, GroupRef, GroupRegion, LARGE_VALUE_MAX, MAX_ENTRIES,
    MAX_RUN_BYTES, ObjectIdentity, PAGE_SIZE, PAGE_TYPE_DATA, PAGE_TYPE_LARGE_DIR, PAYLOAD_END,
    PageBuf, SEGMENT_SIZE, ValueKind, invalid, planted,
};

/// One entry of the open key page.
#[derive(Debug, Clone, Copy)]
struct Pending {
    /// The key is `keys[key_start..key_end]` of the open page.
    key_start: usize,
    key_end: usize,
    seq: Seq,
    vk: ValueKind,
    same_key: bool,
    /// Bytes this entry adds to the value heap (inline value or 16-byte
    /// large reference) and to the run.
    vheap_len: usize,
    run_len: usize,
}

/// What the builder writes: key pages (groups), or the index pages of one
/// level (slice 038).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Key,
    /// Index pages at `level`: every value is inline whatever `(C, O)`
    /// (the index kind rule), the header has kind 1, `ilevel` and `aux`,
    /// and the trailer `page_type` 2. Close rules 4 and 5 never apply (no
    /// value is a `RunValue`).
    Index {
        level: u8,
    },
}

/// The `GB2` group builder (§1.4, §1.5).
///
/// Packs entries, added in internal order (user key ascending, then seq
/// descending), into groups and a large region. Every byte is fixed by the
/// entry stream, the five writer numbers of [`BuilderConfig`] and the
/// [`ObjectIdentity`].
#[derive(Debug)]
pub struct GroupBuilder {
    config: BuilderConfig,
    cutoffs: Cutoffs,
    object_id: u64,
    seed: u64,
    kernels: &'static Kernels,

    /// The group region so far, and one ref per key page. While a group is
    /// open, its key page slot (zeroed) and its run pages so far are the
    /// last pages.
    pages: Vec<PageBuf>,
    refs: Vec<GroupRef>,

    /// The open key page: its entries, keys and value heap; the index of
    /// its slot in `pages` and the bytes of its run so far. The run's full
    /// pages follow the slot in `pages`, hashed into `rhash`; its partial
    /// last page is `run_tail[..run_len % 4096]`.
    open: Vec<Pending>,
    keys: Vec<u8>,
    vheap: Vec<u8>,
    slot: Option<usize>,
    run_len: usize,
    run_tail: Box<PageBuf>,
    rhash: [u64; super::MAX_RUN_PAGES],
    seq_min: Seq,
    seq_max: Seq,
    /// `cp_len` of the open page (common prefix of its first and last key)
    /// and the sum of its key suffixes past `cp_len` and the head bytes.
    cp: usize,
    suffix_sum: usize,
    /// Length of the longest `RunValue` in the open group (0 with none):
    /// rule 5 applies while it is at most `S`.
    max_run_value: usize,

    /// The last entry added, for the order check and `SAME_KEY`.
    last_key: Vec<u8>,
    last_seq: Option<Seq>,

    /// The large region, and which of its pages are directory pages (their
    /// trailers name the final logical page, known at `finish`).
    large: Vec<PageBuf>,
    large_dirs: Vec<usize>,

    /// Slice 038, streaming: pages already handed out by
    /// [`GroupBuilder::drain_closed`]; `pages[0]` is logical page `base`.
    base: u64,
    /// Key pages (or index pages) closed so far, refs drained or not.
    closed_total: u64,
    /// Key pages or the index pages of one level.
    mode: Mode,
    /// Index mode: the open page's first child (its `aux`), and the child
    /// of the entry being added.
    aux: u32,
    next_child: u32,
    /// The class and `SAME_KEY` of the last entry added.
    last_vk: ValueKind,
    last_same_key: bool,
}

impl GroupBuilder {
    /// `InvalidArgument` when `config` is out of range. Builds with the
    /// process-wide kernels (`gluon_simd::kernels()`).
    pub fn new(config: BuilderConfig, object: ObjectIdentity) -> Result<GroupBuilder> {
        Self::with_kernels(config, object, gluon_simd::kernels())
    }

    /// As [`GroupBuilder::new`], building with `kernels` (slice 035: K1,
    /// K10 to K13). Every level gives the same bytes. Tests use this to
    /// force a SIMD level.
    pub fn with_kernels(
        config: BuilderConfig,
        object: ObjectIdentity,
        kernels: &'static Kernels,
    ) -> Result<GroupBuilder> {
        Self::with_buffer(config, object, kernels, Vec::new())
    }

    /// As [`GroupBuilder::with_kernels`], building the region into `pages`:
    /// it is cleared and its capacity kept, so a caller can pass a previous
    /// [`GroupRegion::pages`] back in, and the build writes memory that is
    /// already mapped instead of faulting in a fresh region. The bytes do
    /// not depend on what `pages` held: every page of the region is written
    /// in full (a key page starts zeroed, a run page is copied whole from
    /// the staging page, a large page is pushed whole at `finish`).
    pub fn with_buffer(
        config: BuilderConfig,
        object: ObjectIdentity,
        kernels: &'static Kernels,
        mut pages: Vec<PageBuf>,
    ) -> Result<GroupBuilder> {
        config.validate()?;
        let cutoffs = config.cutoffs()?;
        pages.clear();
        Ok(GroupBuilder {
            config,
            cutoffs,
            object_id: object.object_id,
            seed: object.seed(),
            kernels,
            pages,
            refs: Vec::new(),
            open: Vec::with_capacity(MAX_ENTRIES),
            keys: Vec::new(),
            vheap: Vec::new(),
            slot: None,
            run_len: 0,
            run_tail: Box::new([0u8; PAGE_SIZE]),
            rhash: [0; super::MAX_RUN_PAGES],
            seq_min: 0,
            seq_max: 0,
            cp: 0,
            suffix_sum: 0,
            max_run_value: 0,
            last_key: Vec::new(),
            last_seq: None,
            large: Vec::new(),
            large_dirs: Vec::new(),
            base: 0,
            closed_total: 0,
            mode: Mode::Key,
            aux: 0,
            next_child: 0,
            last_vk: ValueKind::Inline,
            last_same_key: false,
        })
    }

    /// Slice 038: a builder of the index pages of one level (design 03
    /// §1.3, design 04 §1.6), the first at logical page `first_page`. Pages
    /// close by rules 1 to 3 of §1.4 under `config`'s `tie_min_fill`; add
    /// entries with [`GroupBuilder::add_index`].
    pub(crate) fn for_index(
        config: BuilderConfig,
        object: ObjectIdentity,
        kernels: &'static Kernels,
        level: u8,
        first_page: u32,
    ) -> Result<GroupBuilder> {
        let mut b = Self::with_kernels(config, object, kernels)?;
        b.mode = Mode::Index { level };
        b.base = u64::from(first_page);
        Ok(b)
    }

    /// Index mode: appends the separator `(key, seq)` of the child at
    /// logical page `child`, with its index value (`[run, front]` at level
    /// 0, empty above). The rules and errors of [`GroupBuilder::add`].
    pub(crate) fn add_index(
        &mut self,
        key: &[u8],
        seq: Seq,
        value: &[u8],
        child: u32,
    ) -> Result<()> {
        self.next_child = child;
        self.add(key, seq, Kind::Value, value)
    }

    /// Slice 038, streaming: the pages of every closed group (key page,
    /// then run pages), in logical order, not yet handed out.
    pub(crate) fn closed_pages(&self) -> usize {
        self.slot.unwrap_or(self.pages.len())
    }

    /// Slice 038, streaming: hands the pages of every closed group to
    /// `out` as one slice, in logical order, and drops them; the builder's memory then
    /// holds only the open group. An error from `out` is returned; the
    /// builder must not be used after it.
    pub(crate) fn drain_closed(
        &mut self,
        out: &mut dyn FnMut(&[PageBuf]) -> Result<()>,
    ) -> Result<()> {
        let end = self.closed_pages();
        if end == 0 {
            return Ok(());
        }
        out(&self.pages[..end])?;
        self.pages.drain(..end);
        self.base += end as u64;
        if let Some(slot) = self.slot.as_mut() {
            *slot -= end;
        }
        Ok(())
    }

    /// Slice 038: the refs of the pages closed since the last call, in key
    /// order.
    pub(crate) fn drain_refs(&mut self) -> std::vec::Drain<'_, GroupRef> {
        self.refs.drain(..)
    }

    /// The class of the last entry added.
    pub(crate) fn last_class(&self) -> ValueKind {
        self.last_vk
    }

    /// Whether the last entry added has `SAME_KEY` (an older version of
    /// the key before it).
    pub(crate) fn last_same_key(&self) -> bool {
        self.last_same_key
    }

    /// The last user key added.
    pub(crate) fn last_key(&self) -> &[u8] {
        &self.last_key
    }

    /// Slice 038: the bytes the builder holds now (the open group's key
    /// page slot, its run pages and staging page, its keys, values and
    /// entries; the large region; pages closed and not drained), by
    /// capacity: what the builder's buffers hold, used or not (ruling 6).
    pub(crate) fn buffered_bytes(&self) -> u64 {
        let pages = (self.pages.capacity() + self.large.capacity() + 1) as u64 * PAGE_SIZE as u64;
        let ref_keys: usize = self.refs.iter().map(|r| r.last_key.capacity()).sum();
        pages
            + (self.keys.capacity()
                + self.vheap.capacity()
                + self.last_key.capacity()
                + self.open.capacity() * size_of::<Pending>()
                + self.refs.capacity() * size_of::<GroupRef>()
                + ref_keys
                + self.large_dirs.capacity() * size_of::<usize>()) as u64
    }

    /// Appends one entry. Entries arrive in internal order (user key
    /// ascending, seq descending). `InvalidArgument` for a key over 1,024
    /// bytes, a value over 67,108,864 bytes, a tombstone with a value, a seq
    /// above `MAX_SEQ`, or an entry out of internal order; a rejected `add`
    /// leaves the builder unchanged.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        // Every check runs before any state changes (§1.4).
        if key.len() > MAX_KEY_LEN {
            return Err(invalid(format!(
                "group builder: key of {} bytes is above {MAX_KEY_LEN}",
                key.len()
            )));
        }
        if value.len() > LARGE_VALUE_MAX {
            return Err(invalid(format!(
                "group builder: value of {} bytes is above {LARGE_VALUE_MAX}",
                value.len()
            )));
        }
        if kind == Kind::Tombstone && !value.is_empty() {
            return Err(invalid("group builder: a tombstone with a value"));
        }
        if seq > MAX_SEQ {
            return Err(invalid(format!(
                "group builder: seq {seq} is above MAX_SEQ"
            )));
        }
        let same_key = match self.last_seq {
            None => false,
            Some(ls) => match self.last_key.as_slice().cmp(key) {
                Ordering::Less => false,
                Ordering::Equal if seq < ls => true,
                _ => {
                    return Err(invalid(format!(
                        "group builder: entry ({:02x?}, {seq}) is not after ({:02x?}, {ls}) \
                         in internal order",
                        &key[..key.len().min(32)],
                        &self.last_key[..self.last_key.len().min(32)]
                    )));
                }
            },
        };
        let vk = match (self.mode, kind) {
            (_, Kind::Tombstone) => ValueKind::Tombstone,
            // The index kind rule: every index value is inline.
            (Mode::Index { .. }, Kind::Value) => ValueKind::Inline,
            // Canary: an old version classed by `C`, not `O`.
            (Mode::Key, Kind::Value) => self
                .cutoffs
                .class(value.len(), same_key && !planted(Canary::OldVersionInline))?,
        };
        if vk == ValueKind::Inline && value.len() > super::INLINE_LIMIT {
            // Only an index entry can get here (a class is never inline
            // past `C ≤ 2,048`); its value is 0 or 2 bytes.
            return Err(invalid("group builder: an inline value above 2,048 bytes"));
        }
        // Bytes this entry adds to the value heap and to the run.
        let (vheap_add, run_add) = match vk {
            ValueKind::Inline => (value.len(), 0),
            ValueKind::Large => (LARGE_REF_LEN, 0),
            ValueKind::Run => (0, self.run_bytes(value.len())),
            ValueKind::Tombstone => (0, 0),
        };
        // Logical page numbers are u32: a key page, its run and the large
        // region must stay addressable (unreachable in memory, but checked
        // before any change).
        let large_add = if vk == ValueKind::Large {
            let segments = value.len().div_ceil(SEGMENT_SIZE);
            segments.div_ceil(DIR_ENTRIES) + value.len().div_ceil(PAGE_SIZE)
        } else {
            0
        };
        let room = u64::from(u32::MAX) - 2 * (1 + super::MAX_RUN_PAGES as u64);
        // Pages of closed groups, those handed out included: the open
        // group's slot and run pages are the room's `2 × (1 + 64)` margin.
        let closed = self.base + self.slot.unwrap_or(self.pages.len()) as u64;
        if closed > room || (self.large.len() + large_add) as u64 > room - closed {
            return Err(invalid("group builder: the table passes 2^32 pages"));
        }
        // §1.4: any single entry fits a fresh group. Unreachable for
        // validated input; checked before the open page is closed.
        let fresh = Sections::derive(
            1,
            0,
            self.has_vend(vheap_add),
            run_add > 0,
            key.len(),
            vheap_add,
            run_add.div_ceil(PAGE_SIZE),
        );
        if !fresh.fits() || run_add > MAX_RUN_BYTES {
            return Err(invalid(format!(
                "group builder: entry ({:02x?}, {seq}) does not fit a fresh key page",
                &key[..key.len().min(32)]
            )));
        }

        if !self.open.is_empty()
            && self.closes_before(key, seq, vk, value.len(), vheap_add, run_add)
        {
            self.close_page(same_key);
        }

        // Append to the open page; a new group takes its key page slot.
        // `pages` grows as needed (slice 038: no reserve for the longest
        // group, which a streaming builder would hold, and charge, for
        // every table).
        if self.slot.is_none() {
            self.slot = Some(self.pages.len());
            self.pages.resize_with(self.pages.len() + 1, zero_page);
        }
        match vk {
            ValueKind::Inline => self.vheap.extend_from_slice(value),
            ValueKind::Run => {
                // With the `PadRunValues` canary, `run_add` reaches the next
                // page boundary, with zeros.
                self.append_run(value, run_add);
                self.max_run_value = self.max_run_value.max(value.len());
            }
            ValueKind::Large => {
                let r = self.append_large(value);
                self.vheap.extend_from_slice(&r);
            }
            ValueKind::Tombstone => {}
        }
        if self.open.is_empty() {
            self.seq_min = seq;
            self.seq_max = seq;
            self.cp = key.len();
            self.suffix_sum = 0;
            // Index mode: the page's first child is its `aux`.
            self.aux = self.next_child;
        } else {
            self.seq_min = self.seq_min.min(seq);
            self.seq_max = self.seq_max.max(seq);
            let cp = self.cp.min(common_prefix(self.first_key(), key));
            if cp != self.cp {
                self.cp = cp;
                self.suffix_sum = self.suffix_sum_at(cp);
            }
            self.suffix_sum += suffix_len(key, self.cp);
        }
        let key_start = self.keys.len();
        self.keys.extend_from_slice(key);
        self.open.push(Pending {
            key_start,
            key_end: self.keys.len(),
            seq,
            vk,
            same_key,
            vheap_len: vheap_add,
            run_len: run_add,
        });
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.last_seq = Some(seq);
        self.last_vk = vk;
        self.last_same_key = same_key;
        Ok(())
    }

    /// Run bytes a `RunValue` of `len` bytes adds: `len`, or with the
    /// `PadRunValues` canary, up to the next page boundary.
    fn run_bytes(&self, len: usize) -> usize {
        if planted(Canary::PadRunValues) {
            (self.run_len + len).div_ceil(PAGE_SIZE) * PAGE_SIZE - self.run_len
        } else {
            len
        }
    }

    /// Copies a `RunValue` into the run (K13, into the staging page) and
    /// advances the run by `run_add` bytes: `value.len()`, or with
    /// `PadRunValues` up to the next page boundary, with zeros. Each page
    /// the run fills is hashed and appended to the region.
    fn append_run(&mut self, value: &[u8], run_add: usize) {
        let mut src = value;
        while !src.is_empty() {
            let off = self.run_len % PAGE_SIZE;
            let take = src.len().min(PAGE_SIZE - off);
            self.kernels
                .copy_slack(&mut self.run_tail[..], off, &src[..take]);
            self.run_len += take;
            src = &src[take..];
            if self.run_len.is_multiple_of(PAGE_SIZE) {
                self.flush_run_page();
            }
        }
        let mut pad = run_add.saturating_sub(value.len());
        while pad > 0 {
            let off = self.run_len % PAGE_SIZE;
            let take = pad.min(PAGE_SIZE - off);
            self.run_tail[off..off + take].fill(0);
            self.run_len += take;
            pad -= take;
            if self.run_len.is_multiple_of(PAGE_SIZE) {
                self.flush_run_page();
            }
        }
    }

    /// The staging page is run page `(run_len − 1) / 4096`, complete:
    /// hashes it into `rhash` (K1) and appends it to the region.
    fn flush_run_page(&mut self) {
        let j = (self.run_len - 1) / PAGE_SIZE;
        if let Some(h) = self.rhash.get_mut(j) {
            *h = self.kernels.xxh3_4096(&self.run_tail, SEED_FILE);
        }
        self.pages
            .extend_from_slice(std::slice::from_ref(&*self.run_tail));
    }

    fn key_of(&self, e: &Pending) -> &[u8] {
        &self.keys[e.key_start..e.key_end]
    }

    /// The open page's first key (the page is not empty).
    fn first_key(&self) -> &[u8] {
        self.key_of(&self.open[0])
    }

    /// Sum of the open entries' suffixes under prefix length `cp`.
    fn suffix_sum_at(&self, cp: usize) -> usize {
        self.open
            .iter()
            .map(|e| suffix_len(self.key_of(e), cp))
            .sum()
    }

    /// Whether the open (non-empty) key page closes before the entry: the
    /// five close rules of §1.4.
    fn closes_before(
        &self,
        key: &[u8],
        seq: Seq,
        vk: ValueKind,
        len: usize,
        vheap_add: usize,
        run_add: usize,
    ) -> bool {
        let n = self.open.len() + 1;
        // Rule 2: n would pass 256.
        if n > MAX_ENTRIES {
            return true;
        }
        // Rule 3: the tie rule, gated by tie_min_fill.
        let cp = self.cp.min(common_prefix(self.first_key(), key));
        if self.open.len() >= 16 && self.cp - cp > 4 && self.tie_gates() {
            return true;
        }
        // Rule 4: the run would pass 64 pages.
        let run_len = self.run_len + run_add;
        if run_len > MAX_RUN_BYTES {
            return true;
        }
        // Rule 5: the small-value run cap.
        let s = self.config.small_value_max;
        if s > 0
            && vk == ValueKind::Run
            && len <= s
            && (self.max_run_value <= s || planted(Canary::RunCapOnMixed))
            && run_len > self.config.run_cap_pages * PAGE_SIZE
            && !planted(Canary::RunCapIgnored)
        {
            return true;
        }
        // Rule 1: the derived layout with the entry does not fit.
        let suffix_sum = if cp == self.cp {
            self.suffix_sum
        } else {
            self.suffix_sum_at(cp)
        };
        let kheap_len = cp + suffix_sum + suffix_len(key, cp);
        let span = self.seq_max.max(seq) - self.seq_min.min(seq);
        let vheap_len = self.vheap.len() + vheap_add;
        let s = Sections::derive(
            n,
            seq_width(span),
            self.has_vend(vheap_len),
            run_len > 0,
            kheap_len,
            vheap_len,
            run_len.div_ceil(PAGE_SIZE),
        );
        !s.fits()
    }

    /// Slice 060 (§3): whether a key page whose value heap holds
    /// `vheap_len` bytes has a `vend` column. Without `lean_pages`, always;
    /// with it, exactly when the heap is not empty. Index pages always
    /// keep the column (`NO_VEND` is invalid on them).
    #[inline]
    fn has_vend(&self, vheap_len: usize) -> bool {
        !(self.config.lean_pages && self.mode == Mode::Key && vheap_len == 0)
    }

    /// Whether the open page is full enough for the tie rule (§1.4, "Fill
    /// (rule 3)"): the largest of its three shares reaches `tie_min_fill`.
    fn tie_gates(&self) -> bool {
        if planted(Canary::TieNeverGates) {
            return false;
        }
        if planted(Canary::TieAlwaysGates) {
            return true;
        }
        let p = usize::from(self.config.tie_min_fill);
        let n = self.open.len();
        let s = Sections::derive(
            n,
            seq_width(self.seq_max - self.seq_min),
            self.has_vend(self.vheap.len()),
            self.run_len > 0,
            self.cp + self.suffix_sum,
            self.vheap.len(),
            self.run_len.div_ceil(PAGE_SIZE),
        );
        // While rule 5 can still apply to the group, the run share is over
        // R × 4,096 bytes.
        let sv = self.config.small_value_max;
        let run_limit = if sv > 0 && self.run_len > 0 && self.max_run_value <= sv {
            self.config.run_cap_pages * PAGE_SIZE
        } else {
            MAX_RUN_BYTES
        };
        let payload = 100 * s.end >= p * PAYLOAD_END && !planted(Canary::DropFillPayload);
        let run = 100 * self.run_len >= p * run_limit && !planted(Canary::DropFillRun);
        let count = 100 * n >= p * MAX_ENTRIES && !planted(Canary::DropFillCount);
        payload || run || count
    }

    /// Builds one large extent (§1.5): directory pages, then each 64 KiB
    /// segment zero-padded to whole pages. Returns the 16-byte reference.
    /// `add` checked that the region stays below 2^32 pages.
    fn append_large(&mut self, value: &[u8]) -> [u8; LARGE_REF_LEN] {
        let first_page = self.large.len() as u32;
        let segments = value.len().div_ceil(SEGMENT_SIZE);
        let dir_pages = segments.div_ceil(DIR_ENTRIES);
        let dir_start = self.large.len();
        for d in 0..dir_pages {
            self.large.push([0u8; PAGE_SIZE]);
            self.large_dirs.push(dir_start + d);
        }
        let mut entries = Vec::with_capacity(8 * segments);
        for (j, seg) in value.chunks(SEGMENT_SIZE).enumerate() {
            let start = self.large.len();
            for chunk in seg.chunks(PAGE_SIZE) {
                let mut p = [0u8; PAGE_SIZE];
                p[..chunk.len()].copy_from_slice(chunk);
                self.large.push(p);
            }
            // A segment of one page is K1's 4,096-byte shape; a longer one
            // is one XXH3 over the padded segment.
            let h = match &self.large[start..] {
                [one] => self.kernels.xxh3_4096(one, SEED_FILE),
                many => xxh3(many.as_flattened(), SEED_FILE),
            };
            entries.extend_from_slice(&h.to_le_bytes());
            wr64(
                &mut self.large[dir_start + j / DIR_ENTRIES],
                8 * (j % DIR_ENTRIES),
                h,
            );
        }
        let mut r = [0u8; LARGE_REF_LEN];
        r[0..4].copy_from_slice(&first_page.to_le_bytes());
        r[4..8].copy_from_slice(&(value.len() as u32).to_le_bytes());
        r[8..16].copy_from_slice(&xxh3(&entries, SEED_FILE).to_le_bytes());
        r
    }

    /// Writes the open key page into its slot, before its run pages, and
    /// starts a new page. `cont_next`: the next entry has `SAME_KEY`.
    ///
    /// The run's partial last page is zeroed past the run, hashed and
    /// appended; with every `rhash` known, the key page is written with its
    /// checksum (§1.4).
    fn close_page(&mut self, cont_next: bool) {
        let k = self.kernels;
        let n = self.open.len();
        let cp = self.cp;
        let kheap_len = cp + self.suffix_sum;
        let run_pages = self.run_len.div_ceil(PAGE_SIZE);
        let has_run = self.run_len > 0;
        let seq_base = self.seq_min;
        let seq_w = seq_width(self.seq_max - seq_base);
        let has_vend = self.has_vend(self.vheap.len());
        let s = Sections::derive(
            n,
            seq_w,
            has_vend,
            has_run,
            kheap_len,
            self.vheap.len(),
            run_pages,
        );
        debug_assert!(s.fits(), "the open page always fits");
        let slot = match self.slot.take() {
            Some(slot) => slot,
            None => {
                // `add` opens the slot with the group's first entry.
                self.pages.push(zero_page());
                self.pages.len() - 1
            }
        };
        // The run's last page: zero past the run, then hashed and appended.
        let tail = self.run_len % PAGE_SIZE;
        if tail != 0 {
            self.run_tail[tail..].fill(0);
            self.flush_run_page();
        }
        debug_assert_eq!(self.pages.len(), slot + 1 + run_pages);
        // `add` keeps the group region below 2^32 pages.
        let page_no = (self.base + slot as u64) as u32;
        let rhash = self.rhash;
        let (kind_byte, ilevel, aux, page_type) = match self.mode {
            Mode::Key => (KIND_KEY_PAGE, 0, 0, PAGE_TYPE_DATA),
            Mode::Index { level } => (KIND_INDEX_PAGE, level, self.aux, PAGE_TYPE_INDEX),
        };
        // Canary (slice 038): the table builder forgets `CONT_NEXT`.
        let cont_next = cont_next && !(self.mode == Mode::Key && planted(Canary::MissingContNext));

        let es = &self.open;
        let keys = &self.keys;
        let first = &keys[es[0].key_start..es[0].key_end];
        let b = &mut self.pages[slot];

        // Flags.
        let mut flags = 0u16;
        if es[1..].iter().all(|e| !e.same_key) {
            flags |= FLAG_UNIQUE_KEYS;
        }
        if es
            .iter()
            .all(|e| e.vk == ValueKind::Inline && e.key_end - e.key_start - cp >= 4)
        {
            flags |= FLAG_ALL_PLAIN;
        }
        if es[0].same_key {
            flags |= FLAG_CONT_PREV;
        }
        if cont_next {
            flags |= FLAG_CONT_NEXT;
        }
        if es.iter().any(|e| e.vk == ValueKind::Tombstone) {
            flags |= FLAG_HAS_TOMBSTONE;
        }
        if es.iter().any(|e| e.vk == ValueKind::Large) {
            flags |= FLAG_HAS_LARGE;
        }
        if has_run {
            flags |= FLAG_HAS_RUN;
        }
        if !has_vend {
            flags |= FLAG_NO_VEND;
        }

        // Header. Every value fits its field: n ≤ 256, offsets and lengths
        // below 4,072, run_pages ≤ 64.
        b[H_LAYOUT] = LAYOUT_GB2;
        b[H_KIND] = kind_byte;
        wr16(b, H_FLAGS, flags);
        wr16(b, H_N, n as u16);
        wr16(b, H_CP_LEN, cp as u16);
        b[H_SEQ_W] = seq_w as u8;
        b[H_ILEVEL] = ilevel;
        wr16(b, H_SEQ_OFF, s.seq_off as u16);
        wr16(b, H_VEND_OFF, s.vend_off as u16);
        wr16(b, H_KHEAP_OFF, s.kheap_off as u16);
        wr16(b, H_KHEAP_LEN, kheap_len as u16);
        wr16(b, H_VHEAP_OFF, s.vheap_off as u16);
        wr16(b, H_VHEAP_LEN, self.vheap.len() as u16);
        wr16(b, H_RUN_PAGES, run_pages as u16);
        wr64(b, H_SEQ_BASE, seq_base);
        wr64(b, H_SEQ_MAX, self.seq_max);
        wr32(b, H_AUX, aux);
        wr16(b, H_REND_OFF, s.rend_off as u16);
        wr16(b, H_RHASH_OFF, s.rhash_off as u16);
        let p16 = cp.min(16);
        b[H_PREFIX16..H_PREFIX16 + p16].copy_from_slice(&first[..p16]);

        // The columns' inputs. Suffixes are at most 1,020 bytes, value
        // slots at most 2,048 and run steps at most 65,536: each fits.
        let mut klen = [0u16; MAX_ENTRIES];
        let mut vlen = [0u16; MAX_ENTRIES];
        let mut rlen = [0u32; MAX_ENTRIES];
        let mut seqs = [0u64; MAX_ENTRIES];
        for (i, e) in es.iter().enumerate() {
            klen[i] = suffix_len(&keys[e.key_start..e.key_end], cp) as u16;
            vlen[i] = e.vheap_len as u16;
            rlen[i] = e.run_len as u32;
            seqs[i] = e.seq;
        }

        // Groups: heads by K10, kend by K11, tags and kinds per entry. The
        // unused lanes of the last group get the padding head (K10), tag 0
        // and kinds 0 (the slot is zeroed), and kend = kheap_len.
        let mut kend = [0u16; MAX_ENTRIES];
        k.prefix_sum_u16(&klen[..n], cp as u16, &mut kend[..n]);
        let g = n.div_ceil(16);
        for gi in 0..g {
            let go = GROUPS_OFF + GROUP_SIZE * gi;
            let lanes = (n - 16 * gi).min(16);
            let mut raw = [0u8; 64];
            let mut valid = [0u8; 16];
            for li in 0..lanes {
                let e = &es[16 * gi + li];
                let key = &keys[e.key_start..e.key_end];
                let rest_at = e.key_start + cp;
                let v = (e.key_end - rest_at).min(4);
                // Four bytes of the key buffer where it has them: K10
                // ignores those past `valid`.
                match keys.get(rest_at..rest_at + 4) {
                    Some(four) => raw[4 * li..4 * li + 4].copy_from_slice(four),
                    None => raw[4 * li..4 * li + v].copy_from_slice(&key[cp..cp + v]),
                }
                valid[li] = v as u8;
                b[go + G_TAGS + li] = tag(key_hash(key));
                b[go + G_KINDS + li] =
                    e.vk as u8 | (((4 - v) as u8) << 3) | if e.same_key { SAME_KEY } else { 0 };
            }
            let heads = k.heads16(&raw, &valid, lanes);
            b[go..go + 64].copy_from_slice(&heads);
            // Hint gi: the head of the group's last entry.
            b[HINTS_OFF + 4 * gi..HINTS_OFF + 4 * gi + 4]
                .copy_from_slice(&heads[4 * (lanes - 1)..4 * lanes]);
            for li in 0..16 {
                let v = if li < lanes {
                    kend[16 * gi + li]
                } else {
                    kheap_len as u16
                };
                wr16(b, go + G_KEND + 2 * li, v);
            }
        }
        for j in g..16 {
            b[HINTS_OFF + 4 * j..HINTS_OFF + 4 * j + 4].copy_from_slice(&HEAD_PAD_BYTES);
        }

        // The seq column (K12); vend and rend (K11).
        if seq_w > 0 {
            k.seq_column(
                &seqs[..n],
                seq_base,
                seq_w,
                &mut b[s.seq_off..s.seq_off + n * seq_w],
            );
        }
        // Slice 060: a `NO_VEND` page has no column (every `vend` is 0).
        if has_vend {
            let mut vend = [0u16; MAX_ENTRIES];
            k.prefix_sum_u16(&vlen[..n], 0, &mut vend[..n]);
            for (i, v) in vend[..n].iter().enumerate() {
                wr16(b, s.vend_off + 2 * i, *v);
            }
        }
        if has_run {
            let mut rend = [0u32; MAX_ENTRIES];
            k.prefix_sum_u32(&rlen[..n], 0, &mut rend[..n]);
            for (i, r) in rend[..n].iter().enumerate() {
                wr32(b, s.rend_off + 4 * i, *r);
            }
            debug_assert_eq!(rend[n - 1] as usize, self.run_len);
        }

        // The key heap: the prefix, then each suffix by K13 (its slack stays
        // inside the key heap, where the next suffix covers it); the value
        // heap.
        let kheap = &mut b[s.kheap_off..s.kheap_end];
        kheap[..cp].copy_from_slice(&first[..cp]);
        let mut kpos = cp;
        for e in es.iter() {
            let key = &keys[e.key_start..e.key_end];
            let suffix = &key[(cp + 4).min(key.len())..];
            k.copy_slack(kheap, kpos, suffix);
            kpos += suffix.len();
        }
        debug_assert_eq!(kpos, kheap_len);
        k.copy_slack(&mut b[s.vheap_off..s.vheap_end], 0, &self.vheap);

        // rhash, then the trailer and checksum (K1).
        for (j, h) in rhash.iter().enumerate().take(run_pages) {
            wr64(b, s.rhash_off + 8 * j, *h);
        }
        seal(b, self.object_id, page_no, page_type, self.seed, k);

        let last = &es[n - 1];
        self.closed_total += 1;
        self.refs.push(GroupRef {
            page: page_no,
            run: run_pages as u8,
            front: s.vheap_off.div_ceil(64) as u8,
            last_key: keys[last.key_start..last.key_end].to_vec(),
            last_seq: last.seq,
        });

        // Start a new page; the buffers keep their capacity.
        self.open.clear();
        self.keys.clear();
        self.vheap.clear();
        self.run_len = 0;
        self.cp = 0;
        self.suffix_sum = 0;
        self.max_run_value = 0;
    }

    /// Closes the last group and appends the large region.
    /// `InvalidArgument` when no entry was added.
    ///
    /// After [`GroupBuilder::drain_closed`] (slice 038, streaming), the
    /// region's `pages` are only those not handed out yet (the last
    /// groups, then the large region) and `refs` only those not drained;
    /// the counts are the whole region's.
    pub fn finish(self) -> Result<GroupRegion> {
        let (mut region, mut large) = self.finish_split()?;
        region.pages.append(&mut large);
        Ok(region)
    }

    /// As [`GroupBuilder::finish`], with the large region returned apart:
    /// the region's `pages` are the group region's only. A streaming caller
    /// hands both to its sink without first copying them into one buffer
    /// (slice 038, ruling 6: no uncharged copy of the large region).
    pub(crate) fn finish_split(mut self) -> Result<(GroupRegion, Vec<PageBuf>)> {
        if self.open.is_empty() {
            return Err(invalid("group builder: finish with no entries"));
        }
        self.close_page(false);
        // `add` keeps both regions below 2^32 pages together.
        let group_pages = (self.base + self.pages.len() as u64) as u32;
        let large_pages = self.large.len() as u32;
        for &d in &self.large_dirs {
            let page_no = group_pages + d as u32;
            seal(
                &mut self.large[d],
                self.object_id,
                page_no,
                PAGE_TYPE_LARGE_DIR,
                self.seed,
                self.kernels,
            );
        }
        let key_pages = self.closed_total as u32;
        Ok((
            GroupRegion {
                pages: self.pages,
                key_pages,
                group_pages,
                large_pages,
                refs: self.refs,
            },
            self.large,
        ))
    }
}

/// A zeroed page, built in place by `resize_with`.
fn zero_page() -> PageBuf {
    [0u8; PAGE_SIZE]
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: [7; 16],
        origin_shard: 3,
        object_id: 42,
        nonce: 9,
    };

    type Entry = (Vec<u8>, Seq, Kind, Vec<u8>);

    /// Inline values, `RunValue`s (some crossing pages, some groups ending
    /// mid-page), tombstones, older versions and a large value, under the
    /// default writer numbers.
    fn entries(salt: u8, n: usize) -> Vec<Entry> {
        let mut out = Vec::new();
        for i in 0..n {
            let key = format!("key-{salt:02x}-{i:06}").into_bytes();
            let len = match i % 7 {
                0 => 0,
                1 => 40,
                2 => 700,
                3 => 1_536,
                4 => 5_000,
                5 => 3_000,
                _ => 100,
            };
            let (kind, value) = if i % 13 == 12 {
                (Kind::Tombstone, Vec::new())
            } else {
                let v = (0..len)
                    .map(|j: usize| (j as u8).wrapping_mul(31) ^ salt ^ i as u8)
                    .collect();
                (Kind::Value, v)
            };
            out.push((key.clone(), 1_000 + i as Seq, kind, value));
            if i % 11 == 0 {
                out.push((key, 500 + i as Seq, Kind::Value, vec![salt; 900]));
            }
        }
        let big = vec![salt ^ 0x5A; 200_000];
        out.push((format!("zz-{salt:02x}").into_bytes(), 1, Kind::Value, big));
        out
    }

    fn build(es: &[Entry], buffer: Option<Vec<PageBuf>>) -> GroupRegion {
        let k = gluon_simd::kernels();
        let c = BuilderConfig::default();
        let mut b = match buffer {
            Some(pages) => GroupBuilder::with_buffer(c, ID, k, pages),
            None => GroupBuilder::with_kernels(c, ID, k),
        }
        .expect("builder");
        for (key, seq, kind, value) in es {
            b.add(key, *seq, *kind, value).expect("add");
        }
        b.finish().expect("finish")
    }

    fn assert_same(got: &GroupRegion, want: &GroupRegion, what: &str) {
        assert_eq!(got.pages.len(), want.pages.len(), "{what}: page count");
        for (p, (g, w)) in got.pages.iter().zip(&want.pages).enumerate() {
            assert!(g == w, "{what}: page {p} differs");
        }
        assert_eq!(
            (got.key_pages, got.group_pages, got.large_pages),
            (want.key_pages, want.group_pages, want.large_pages),
            "{what}: counts"
        );
        assert_eq!(got.refs.len(), want.refs.len(), "{what}: refs");
    }

    #[test]
    fn with_buffer_bytes_equal_with_kernels_for_any_reused_buffer() {
        let small = entries(0x11, 300);
        let big = entries(0x22, 900);
        let want_small = build(&small, None);
        let want_big = build(&big, None);
        assert!(want_big.pages.len() > want_small.pages.len());

        // Garbage pages, more of them than either region has.
        let garbage = vec![[0xA5u8; PAGE_SIZE]; want_big.pages.len() + 7];
        assert_same(&build(&small, Some(garbage)), &want_small, "garbage");

        // The buffer of a larger, different region; its capacity is kept.
        let prev = build(&big, None).pages;
        let cap = prev.capacity();
        let got = build(&small, Some(prev));
        assert_same(&got, &want_small, "larger region's buffer");
        assert!(got.pages.capacity() >= cap, "capacity kept");

        // The larger region again, in the smaller region's buffer.
        assert_same(&build(&big, Some(got.pages)), &want_big, "regrow");

        // An empty buffer with some capacity.
        let empty = Vec::with_capacity(3);
        assert_same(&build(&big, Some(empty)), &want_big, "empty");
    }
}
