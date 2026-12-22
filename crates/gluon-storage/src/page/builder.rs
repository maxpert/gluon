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

use crate::coding::SEED_FILE;
use crate::error::{Error, Result};
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, Seq, key_hash, tag};

use super::canary::Canary;
use super::index::{KIND_INDEX_PAGE, PAGE_TYPE_INDEX};
use super::large::{LargeRegion, LargeSource};
use super::layout::*;
/// Slice CB (F5): a packed value's stored length, `2..=65,535`.
const PACKED_MIN: usize = gluon_simd::page::PACKED_MIN as usize;
const PACKED_RUN_MAX: usize = gluon_simd::page::PACKED_RUN_MAX as usize;

use super::{
    BuilderConfig, Cutoffs, DIR_ENTRIES, GroupRef, GroupRegion, LARGE_VALUE_MAX, MAX_ENTRIES,
    MAX_RUN_BYTES, ObjectIdentity, PAGE_SIZE, PAGE_TYPE_DATA, PAYLOAD_END, PageBuf, SEGMENT_SIZE,
    ValueKind, ValueLayout, invalid, planted,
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

    /// The large region: owned bytes, or references into a compaction's
    /// inputs or a flush's memtable, copied by `finish` (slice MEM-2). Its directory pages are
    /// sealed as they are written: their trailers name the final logical
    /// page, known at `finish`.
    large: LargeRegion,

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
    /// IL3 (design 06 §I.2, §I.4.1): the value stream, under
    /// [`ValueLayout::Interleaved`] (key mode only); `None` under `Runs`.
    ilv: Option<Box<Ilv>>,
    /// Slice CB (design 06 §3.1): the dictionary slot the packed values
    /// were encoded with (0: none) and its `dict_id`
    /// ([`GroupBuilder::set_dict`]).
    dict_slot: u16,
    dict_id: u64,
}

/// IL3 (design 06 §I.2.1, §I.2.2, §I.4.1): the state of an ILV table's
/// value stream. Value pages live in the builder's `pages` at their
/// logical place: each one directly after the key page that writes its
/// first byte.
#[derive(Debug)]
struct Ilv {
    /// `max_back`, `1..=16`.
    max_back: u64,
    /// The page buffer's capacity, `97 + max_back` pages (§I.4.3).
    cap: usize,
    /// The stream's partial last page: its index in `pages` and the bytes
    /// of it used (`1..=4,095`).
    partial: Option<(usize, usize)>,
    /// Closed key pages whose range ends in the partial page (step 5):
    /// their index in `pages` and the offset of their last `rhash` entry.
    /// At most `max_back + 1`.
    pending: Vec<(usize, usize)>,
    /// The open key page's range, set by its first out-of-line value: its
    /// head and the logical page of its first covered page.
    head: usize,
    base: u64,
    /// Covered pages of the open range hashed into `rhash` so far.
    done: usize,
    /// The get map's records, one per closed key page (§I.4.2).
    map: Vec<u8>,
    /// IL9 (§I.4.1 step 7, I6): where the last closed range ended: its
    /// last covered page (logical) and the offset just past its last byte
    /// there (`1..=4,096`), computed from that range's own head and
    /// length. A range that continues a page must start exactly there.
    last_end: Option<(u64, usize)>,
    /// The most pages `pages` has held (the `page_buffer` test hook).
    peak: usize,
    /// A builder check failed (§I.4.1 step 7): every later call fails.
    broken: bool,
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
        // IL3 (§I.4.3): the ILV page buffer is allocated once, at exactly
        // `97 + max_back` pages, and never grows; a recycled buffer of
        // another capacity is replaced.
        let ilv = match (config.value_layout, config.ilv_buffer_pages()) {
            (ValueLayout::Interleaved { max_back }, Some(cap)) => {
                if planted(Canary::IlvBufferGrows) {
                    pages = Vec::new();
                } else if pages.capacity() != cap {
                    pages = Vec::with_capacity(cap);
                }
                Some(Box::new(Ilv {
                    max_back: u64::from(max_back),
                    cap,
                    partial: None,
                    pending: Vec::with_capacity(usize::from(max_back) + 1),
                    head: 0,
                    base: 0,
                    done: 0,
                    map: Vec::new(),
                    last_end: None,
                    peak: 0,
                    broken: false,
                }))
            }
            _ => None,
        };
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
            large: LargeRegion::default(),
            base: 0,
            closed_total: 0,
            mode: Mode::Key,
            aux: 0,
            next_child: 0,
            last_vk: ValueKind::Inline,
            last_same_key: false,
            ilv,
            dict_slot: 0,
            dict_id: 0,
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
        // Index pages never take the ILV layout (rule I1).
        let config = BuilderConfig {
            value_layout: ValueLayout::Runs,
            ..config
        };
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
        let open = self.slot.unwrap_or(self.pages.len());
        match self.ilv.as_deref() {
            None => open,
            // IL3: the partial page and the key pages waiting for it are
            // not final (pages reach the sink in order).
            Some(i) => {
                let p = i.pending.first().map_or(open, |p| p.0);
                open.min(p).min(i.partial.map_or(open, |c| c.0))
            }
        }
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
        if let Some(i) = self.ilv.as_deref_mut() {
            for p in i.pending.iter_mut() {
                p.0 -= end;
            }
            if let Some(c) = i.partial.as_mut() {
                c.0 -= end;
            }
        }
        Ok(())
    }

    /// IL3 test hook (design 06 §I.4.3): the page buffer's length, its
    /// capacity, and the most pages it has held (tracked under
    /// `Interleaved`; under `Runs`, its length now).
    pub(crate) fn page_buffer(&self) -> (usize, usize, usize) {
        let len = self.pages.len();
        let peak = self.ilv.as_deref().map_or(len, |i| i.peak.max(len));
        (len, self.pages.capacity(), peak)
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
    /// entries; what the large region holds; pages closed and not drained), by
    /// capacity: what the builder's buffers hold, used or not (ruling 6).
    pub(crate) fn buffered_bytes(&self) -> u64 {
        let pages = (self.pages.capacity() + 1) as u64 * PAGE_SIZE as u64;
        let ref_keys: usize = self.refs.iter().map(|r| r.last_key.capacity()).sum();
        pages
            + (self.keys.capacity()
                + self.vheap.capacity()
                + self.last_key.capacity()
                + self.open.capacity() * size_of::<Pending>()
                + self.refs.capacity() * size_of::<GroupRef>()
                + ref_keys
                + self.large.memory_bytes()
                + self.ilv.as_deref().map_or(0, |i| {
                    i.map.capacity() + i.pending.capacity() * size_of::<(usize, usize)>()
                })) as u64
    }

    /// Slice CB (C4 test hook, design 06 §3.1): the dictionary slot that
    /// the packed values added from now on were encoded with (0: none;
    /// `1..=8`: the footer's directory entry), and that slot's `dict_id`.
    /// A key page holding a packed value gets trailer codec 1, trailer
    /// `dict` = `slot` and header `aux` = the low 32 bits of `dict_id`
    /// (0 with slot 0); a key page holding none keeps codec, `dict` and
    /// `aux` 0 (F2). Called before the first `add` or `add_packed`, else
    /// `InvalidArgument`; `InvalidArgument` for a slot above 8, or a slot
    /// of 0 with a non-zero `dict_id`.
    pub fn set_dict(&mut self, slot: u16, dict_id: u64) -> Result<()> {
        if self.last_seq.is_some() || self.closed_total > 0 {
            return Err(invalid("group builder: set_dict after the first entry"));
        }
        if usize::from(slot) > super::MAX_DICTS {
            return Err(invalid(format!(
                "group builder: dictionary slot {slot} is above {}",
                super::MAX_DICTS
            )));
        }
        if slot == 0 && dict_id != 0 {
            return Err(invalid("group builder: a dict_id with dictionary slot 0"));
        }
        self.dict_slot = slot;
        self.dict_id = dict_id;
        Ok(())
    }

    /// Slice CB (C4 test hook, design 06 §3.1 "A value's class follows its
    /// stored length"): appends one packed value, `stored` being its stored
    /// bytes (`varint raw_len`, then one simdlz block v1), in internal
    /// order as [`GroupBuilder::add`]. Placed by `stored.len()` against the
    /// entry's cutoff (`C`, or `O` for an older version of the previous
    /// key): at or under it, kind 2 (`PackedValue`) in the value heap;
    /// above it, kind 5 (`PackedRun`) in the group's run, or under
    /// `ValueLayout::Interleaved` in the table's value stream. The step
    /// rules of F5 bound `stored.len()` to `2..=65,535`: anything else is
    /// `InvalidArgument`, and a rejected call leaves the builder unchanged.
    pub fn add_packed(&mut self, key: &[u8], seq: Seq, stored: &[u8]) -> Result<()> {
        if !(PACKED_MIN..=PACKED_RUN_MAX).contains(&stored.len()) {
            return Err(invalid(format!(
                "group builder: a packed value of {} stored bytes is outside \
                 {PACKED_MIN}..={PACKED_RUN_MAX}",
                stored.len()
            )));
        }
        if self.mode != Mode::Key {
            return Err(invalid("group builder: a packed value on an index page"));
        }
        if self.ilv.is_some() {
            self.add_as::<true, true>(key, seq, Kind::Value, stored, None)
        } else {
            self.add_as::<false, true>(key, seq, Kind::Value, stored, None)
        }
    }

    /// Slice CE (C9b, design 06 §4.4: "a value that closes the open group
    /// is decided again under the new group"): whether a `Value` entry
    /// `(key, seq)` of `len` stored bytes (`packed`: a packed value's
    /// stored bytes, placed as [`GroupBuilder::add_packed`] places them;
    /// else a raw value, as [`GroupBuilder::add`]) would close the open
    /// key page before it is added. Changes nothing. `false` with no open
    /// page, on an index builder, and for a length `add` would reject.
    pub(crate) fn would_close(&self, key: &[u8], seq: Seq, len: usize, packed: bool) -> bool {
        if self.open.is_empty() || self.mode != Mode::Key {
            return false;
        }
        let same_key = self.same_key_as_last(key, seq);
        let vk = if packed {
            if len <= self.cutoffs.limit(same_key) {
                ValueKind::PackedValue
            } else {
                ValueKind::PackedRun
            }
        } else {
            match self
                .cutoffs
                .class(len, same_key && !planted(Canary::OldVersionInline))
            {
                Ok(k) => k,
                Err(_) => return false,
            }
        };
        let (vheap_add, run_add) = match vk {
            ValueKind::Inline | ValueKind::PackedValue => (len, 0),
            ValueKind::Large => (LARGE_REF_LEN, 0),
            ValueKind::Run => (0, self.run_bytes(len)),
            ValueKind::PackedRun => (0, len),
            ValueKind::Tombstone => (0, 0),
        };
        if self.ilv.is_some() {
            self.closes_before::<true>(key, seq, vk, len, vheap_add, run_add)
        } else {
            self.closes_before::<false>(key, seq, vk, len, vheap_add, run_add)
        }
    }

    /// Slice CE (C9b): closes the open key page now, as `add` would before
    /// an entry `(key, seq)` that does not fit it (the close rules are not
    /// consulted), so that the next entry, which must be `(key, seq)`,
    /// starts a new group. Nothing happens with no open page.
    pub(crate) fn close_open(&mut self, key: &[u8], seq: Seq) -> Result<()> {
        if self.ilv.as_deref().is_some_and(|i| i.broken) {
            return Err(Error::Poisoned);
        }
        if self.open.is_empty() || self.mode != Mode::Key {
            return Ok(());
        }
        let same_key = self.same_key_as_last(key, seq);
        if self.ilv.is_some() {
            self.close_page::<true>(same_key)
        } else {
            self.close_page::<false>(same_key)
        }
    }

    /// Slice CE (C9b): the key pages closed so far: the ordinal of the open
    /// group (the next one, when none is open).
    pub(crate) fn closed_groups(&self) -> u64 {
        self.closed_total
    }

    /// Whether `(key, seq)` would be an older version of the last entry
    /// added (`SAME_KEY`).
    #[inline]
    fn same_key_as_last(&self, key: &[u8], seq: Seq) -> bool {
        matches!(self.last_seq, Some(ls) if self.last_key.as_slice() == key && seq < ls)
    }

    /// Appends one entry. Entries arrive in internal order (user key
    /// ascending, seq descending). `InvalidArgument` for a key over 1,024
    /// bytes, a value over 67,108,864 bytes, a tombstone with a value, a seq
    /// above `MAX_SEQ`, or an entry out of internal order; a rejected `add`
    /// leaves the builder unchanged.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        // IL3: one branch on the layout; each body is compiled apart, so
        // the runs path is the code it was.
        if self.ilv.is_some() {
            self.add_as::<true, false>(key, seq, kind, value, None)
        } else {
            self.add_as::<false, false>(key, seq, kind, value, None)
        }
    }

    /// Slice MEM-2: [`GroupBuilder::add`] of the large value `large`, left
    /// in a compaction's input or a flush's memtable: `finish` copies it. Its length and `check`
    /// give the reference, so the pages are those `add` writes of its bytes.
    pub(crate) fn add_large(&mut self, key: &[u8], seq: Seq, large: &LargeSource) -> Result<()> {
        if self.ilv.is_some() {
            self.add_as::<true, false>(key, seq, Kind::Value, &[], Some(large))
        } else {
            self.add_as::<false, false>(key, seq, Kind::Value, &[], Some(large))
        }
    }

    /// [`GroupBuilder::add`] under `Interleaved` (`ILV`) or `Runs`; with
    /// `PACKED`, [`GroupBuilder::add_packed`] (`value` is the stored bytes,
    /// `kind` is `Value`, its length checked); with `input`,
    /// [`GroupBuilder::add_large`] (`value` is empty).
    #[inline(always)]
    fn add_as<const ILV: bool, const PACKED: bool>(
        &mut self,
        key: &[u8],
        seq: Seq,
        kind: Kind,
        value: &[u8],
        input: Option<&LargeSource>,
    ) -> Result<()> {
        if ILV && self.ilv.as_deref().is_some_and(|i| i.broken) {
            return Err(Error::Poisoned);
        }
        // Every check runs before any state changes (§1.4).
        let len = input.map_or(value.len(), LargeSource::len);
        if key.len() > MAX_KEY_LEN {
            return Err(invalid(format!(
                "group builder: key of {} bytes is above {MAX_KEY_LEN}",
                key.len()
            )));
        }
        if len > LARGE_VALUE_MAX {
            return Err(invalid(format!(
                "group builder: value of {len} bytes is above {LARGE_VALUE_MAX}"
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
            // Slice CB (§3.1, F8): a packed value's class follows its
            // stored length: inline (kind 2) at or under the cutoff, out of
            // line (kind 5) above.
            _ if PACKED => {
                if value.len() <= self.cutoffs.limit(same_key) {
                    ValueKind::PackedValue
                } else {
                    ValueKind::PackedRun
                }
            }
            (_, Kind::Tombstone) => ValueKind::Tombstone,
            // The index kind rule: every index value is inline.
            (Mode::Index { .. }, Kind::Value) => ValueKind::Inline,
            // Canary: an old version classed by `C`, not `O`.
            (Mode::Key, Kind::Value) => self
                .cutoffs
                .class(len, same_key && !planted(Canary::OldVersionInline))?,
        };
        if vk == ValueKind::Inline && value.len() > super::INLINE_LIMIT {
            // Only an index entry can get here (a class is never inline
            // past `C ≤ 2,048`); its value is 0 or 2 bytes.
            return Err(invalid("group builder: an inline value above 2,048 bytes"));
        }
        if input.is_some() && vk != ValueKind::Large {
            // Unreachable: a class follows the length, and a value left
            // elsewhere has one only `Large` holds.
            return Err(invalid("group builder: a large reference to a short value"));
        }
        // Bytes this entry adds to the value heap and to the run.
        let (vheap_add, run_add) = match vk {
            ValueKind::Inline => (value.len(), 0),
            ValueKind::Large => (LARGE_REF_LEN, 0),
            ValueKind::Run => (0, self.run_bytes(value.len())),
            ValueKind::Tombstone => (0, 0),
            // Slice CB: only `add_packed` classes a value as packed; its
            // stored bytes, exactly (no `PadRunValues` padding).
            ValueKind::PackedValue => (value.len(), 0),
            ValueKind::PackedRun => (0, value.len()),
        };
        // Logical page numbers are u32: a key page, its run and the large
        // region must stay addressable (unreachable in memory, but checked
        // before any change).
        let large_add = if vk == ValueKind::Large {
            let segments = len.div_ceil(SEGMENT_SIZE);
            segments.div_ceil(DIR_ENTRIES) + len.div_ceil(PAGE_SIZE)
        } else {
            0
        };
        let room = u64::from(u32::MAX) - 2 * (1 + super::MAX_RUN_PAGES as u64);
        // Pages of closed groups, those handed out included: the open
        // group's slot and run pages are the room's `2 × (1 + 64)` margin.
        let closed = self.base + self.slot.unwrap_or(self.pages.len()) as u64;
        if closed > room || (self.large.pages() + large_add) as u64 > room - closed {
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

        if !self.open.is_empty() && self.closes_before::<ILV>(key, seq, vk, len, vheap_add, run_add)
        {
            self.close_page::<ILV>(same_key)?;
        }

        // Append to the open page; a new group takes its key page slot.
        // `pages` grows as needed (slice 038: no reserve for the longest
        // group, which a streaming builder would hold, and charge, for
        // every table). IL3: the ILV buffer never grows (§I.4.3).
        if self.slot.is_none() {
            if ILV {
                self.ilv_open_slot()?;
            } else {
                self.slot = Some(self.pages.len());
                self.pages.resize_with(self.pages.len() + 1, zero_page);
            }
        }
        match vk {
            ValueKind::Inline => self.vheap.extend_from_slice(value),
            ValueKind::Run if ILV => {
                self.append_ilv(value)?;
                self.max_run_value = self.max_run_value.max(value.len());
            }
            ValueKind::Run => {
                // With the `PadRunValues` canary, `run_add` reaches the next
                // page boundary, with zeros.
                self.append_run(value, run_add);
                self.max_run_value = self.max_run_value.max(value.len());
            }
            ValueKind::Large => {
                let r = self.append_large(value, input);
                self.vheap.extend_from_slice(&r);
            }
            ValueKind::Tombstone => {}
            // Slice CB: a packed value's stored bytes, where a raw value of
            // its class goes.
            ValueKind::PackedValue => self.vheap.extend_from_slice(value),
            ValueKind::PackedRun if ILV => {
                self.append_ilv(value)?;
                self.max_run_value = self.max_run_value.max(value.len());
            }
            ValueKind::PackedRun => {
                self.append_run(value, run_add);
                self.max_run_value = self.max_run_value.max(value.len());
            }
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
    fn closes_before<const ILV: bool>(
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
        if self.open.len() >= 16 && self.cp - cp > 4 && self.tie_gates::<ILV>() {
            return true;
        }
        // Rule 4: the run would pass 64 pages. IL3 (I2): on an ILV page,
        // the range from its head (after the eager close, §I.4.1 step 4).
        let run_len = self.run_len + run_add;
        if ILV {
            if run_len > 0 && self.ilv_head() + run_len > MAX_RUN_BYTES {
                return true;
            }
        } else if run_len > MAX_RUN_BYTES {
            return true;
        }
        // Rule 5: the small-value run cap.
        let s = self.config.small_value_max;
        if s > 0
            && matches!(vk, ValueKind::Run | ValueKind::PackedRun)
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
        let s = self.derive_open::<ILV>(
            n,
            seq_width(span),
            self.has_vend(vheap_len),
            kheap_len,
            vheap_len,
            run_len,
        );
        !s.fits()
    }

    /// The open page's sections with a run (range) of `run_len` bytes. On
    /// an ILV page (IL3, I3) the range covers `ceil((head + run_len) /
    /// 4,096)` pages from the head it has (or would get, after the eager
    /// close), and the head adds 8 bytes; a page without a range has no
    /// head.
    #[inline(always)]
    fn derive_open<const ILV: bool>(
        &self,
        n: usize,
        seq_w: usize,
        has_vend: bool,
        kheap_len: usize,
        vheap_len: usize,
        run_len: usize,
    ) -> Sections {
        if ILV && run_len > 0 {
            let covered = (self.ilv_head() + run_len).div_ceil(PAGE_SIZE);
            Sections::derive_ilv(n, seq_w, has_vend, kheap_len, vheap_len, covered)
        } else {
            Sections::derive(
                n,
                seq_w,
                has_vend,
                run_len > 0,
                kheap_len,
                vheap_len,
                run_len.div_ceil(PAGE_SIZE),
            )
        }
    }

    /// IL3 (§I.4.1 steps 2 and 4): the head of the open page's range: the
    /// one it took with its first out-of-line value, or before that the
    /// one it would take (the stream's offset in its partial page, which
    /// the eager close kept within `max_back`; 0 when there is none).
    #[inline]
    fn ilv_head(&self) -> usize {
        match self.ilv.as_deref() {
            Some(i) if self.run_len > 0 => i.head,
            Some(i) => i.partial.map_or(0, |p| p.1),
            None => 0,
        }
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
    fn tie_gates<const ILV: bool>(&self) -> bool {
        if planted(Canary::TieNeverGates) {
            return false;
        }
        if planted(Canary::TieAlwaysGates) {
            return true;
        }
        let p = usize::from(self.config.tie_min_fill);
        let n = self.open.len();
        let s = self.derive_open::<ILV>(
            n,
            seq_width(self.seq_max - self.seq_min),
            self.has_vend(self.vheap.len()),
            self.cp + self.suffix_sum,
            self.vheap.len(),
            self.run_len,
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

    /// Adds one large extent (§1.5) to the large region: `value`'s bytes, or
    /// a value left elsewhere (`input`). Returns the 16-byte reference.
    /// `add` checked that the region stays below 2^32 pages.
    fn append_large(&mut self, value: &[u8], input: Option<&LargeSource>) -> [u8; LARGE_REF_LEN] {
        let first_page = self.large.pages() as u32;
        let (len, check) = match input {
            Some(v) => {
                self.large.push_left(v);
                (v.len(), v.check())
            }
            None => (value.len(), self.large.push_owned(value, self.kernels)),
        };
        let mut r = [0u8; LARGE_REF_LEN];
        r[0..4].copy_from_slice(&first_page.to_le_bytes());
        r[4..8].copy_from_slice(&(len as u32).to_le_bytes());
        r[8..16].copy_from_slice(&check.to_le_bytes());
        r
    }

    /// Writes the open key page into its slot, before its run pages, and
    /// starts a new page. `cont_next`: the next entry has `SAME_KEY`.
    ///
    /// The run's partial last page is zeroed past the run, hashed and
    /// appended; with every `rhash` known, the key page is written with its
    /// checksum (§1.4).
    ///
    /// IL3 (`ILV`, §I.4.1 step 5): the key page gets the ILV head and the
    /// hashes of its complete covered pages; when its range ends in the
    /// stream's partial page it waits, unsealed, for that page to complete.
    /// Then the eager `max_back` close is tested (§I.2.2).
    fn close_page<const ILV: bool>(&mut self, cont_next: bool) -> Result<()> {
        let k = self.kernels;
        let n = self.open.len();
        let cp = self.cp;
        let kheap_len = cp + self.suffix_sum;
        let has_run = self.run_len > 0;
        // IL3: the open range (head, base, hashes done) and its covered
        // and own pages; a runs page's run pages.
        let (ihead, ibase, idone) = match self.ilv.as_deref() {
            Some(i) if ILV && has_run => (i.head, i.base, i.done),
            _ => (0, 0, 0),
        };
        let covered = if ILV && has_run {
            (ihead + self.run_len).div_ceil(PAGE_SIZE)
        } else {
            0
        };
        let run_pages = if ILV {
            covered - usize::from(ihead > 0 && has_run)
        } else {
            self.run_len.div_ceil(PAGE_SIZE)
        };
        let seq_base = self.seq_min;
        let seq_w = seq_width(self.seq_max - seq_base);
        let has_vend = self.has_vend(self.vheap.len());
        let s = self.derive_open::<ILV>(
            n,
            seq_w,
            has_vend,
            kheap_len,
            self.vheap.len(),
            self.run_len,
        );
        debug_assert!(s.fits(), "the open page always fits");
        let slot = match self.slot.take() {
            Some(slot) => slot,
            None if ILV => return Err(self.ilv_fail("a key page closed with no slot")),
            None => {
                // `add` opens the slot with the group's first entry.
                self.pages.push(zero_page());
                self.pages.len() - 1
            }
        };
        // The run's last page: zero past the run, then hashed and appended.
        // IL3: an ILV range's pages are the stream's, completed as they
        // fill (or when the stream's partial page closes).
        let tail = self.run_len % PAGE_SIZE;
        if !ILV && tail != 0 {
            self.run_tail[tail..].fill(0);
            self.flush_run_page();
        }
        // `add` keeps the group region below 2^32 pages.
        let page_no = (self.base + slot as u64) as u32;
        if ILV {
            // §I.4.1 step 7 (I2, the placement rule): checked errors.
            let own_ok = self.pages.len() == slot + 1 + run_pages;
            let i2_ok = !has_run
                || ((1..=super::MAX_RUN_PAGES).contains(&covered)
                    && ihead < PAGE_SIZE
                    && if ihead > 0 {
                        u64::from(page_no)
                            .checked_sub(ibase)
                            .is_some_and(|d| (1..=u64::from(ILV_BACK_MAX)).contains(&d))
                    } else {
                        ibase == u64::from(page_no) + 1
                    });
            if !own_ok || !i2_ok || (has_run && idone + 1 < covered) {
                return Err(self.ilv_fail("an ILV key page breaks I2 or the placement rule"));
            }
            // IL9 (§I.4.1 step 7, I6), once per range: a range that
            // continues a page starts exactly where the range before ended,
            // mid-page; then this range's end is where the next must start.
            if has_run {
                let last_end = self.ilv.as_deref().and_then(|i| i.last_end);
                if ihead > 0 && last_end != Some((ibase, ihead)) {
                    return Err(self.ilv_fail(
                        "I6: a range does not start where the stream's range before it ended",
                    ));
                }
                let total = ihead + self.run_len;
                let j = covered - 1;
                let last_page = if j == 0 {
                    ibase
                } else if ihead > 0 {
                    u64::from(page_no) + j as u64
                } else {
                    ibase + j as u64
                };
                if let Some(i) = self.ilv.as_deref_mut() {
                    i.last_end = Some((last_page, total - j * PAGE_SIZE));
                }
            }
            self.ilv_record(page_no, ihead, ibase, has_run);
        } else {
            debug_assert_eq!(self.pages.len(), slot + 1 + run_pages);
        }
        let rhash = self.rhash;
        // Slice CB (§3.1, F2, F4): a key page with a packed value has
        // trailer codec 1, the builder's dictionary slot and, with a slot,
        // `aux` = its `dict_id`'s low 32 bits; any other page 0, 0, 0.
        let packed = self.mode == Mode::Key
            && self
                .open
                .iter()
                .any(|e| matches!(e.vk, ValueKind::PackedValue | ValueKind::PackedRun));
        let (codec, dict) = if packed { (1, self.dict_slot) } else { (0, 0) };
        let key_aux = if packed && self.dict_slot > 0 {
            self.dict_id as u32
        } else {
            0
        };
        let (kind_byte, ilevel, aux, page_type) = match self.mode {
            Mode::Key => (KIND_KEY_PAGE, 0, key_aux, PAGE_TYPE_DATA),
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
        if ILV {
            flags |= FLAG_ILV;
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
            if ILV {
                // IL3 (§I.2.3): the ILV head after `rend`: `base`, `head`,
                // a reserved zero. I2 checked both fit.
                let at = s.rend_off + 4 * n;
                wr32(b, at, ibase as u32);
                wr16(b, at + 4, ihead as u16);
                wr16(b, at + 6, 0);
            }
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

        // rhash, then the trailer and checksum (K1). IL3: the hashes of
        // the covered pages complete so far; a key page whose last covered
        // page is the stream's partial page waits for it (step 5).
        let mut wait = None;
        if ILV {
            for (j, h) in rhash.iter().enumerate().take(idone.min(covered)) {
                wr64(b, s.rhash_off + 8 * j, *h);
            }
            if idone < covered && !planted(Canary::IlvSealBeforeLastHash) {
                // Sealed when its last covered page completes; the trailer
                // `codec` and `dict` are written now, kept by that seal.
                b[T_CODEC] = codec;
                wr16(b, T_RESERVED, dict);
                wait = Some((slot, s.rhash_off + 8 * (covered - 1)));
            } else {
                seal_with(
                    b,
                    self.object_id,
                    page_no,
                    page_type,
                    self.seed,
                    k,
                    codec,
                    dict,
                );
            }
        } else {
            for (j, h) in rhash.iter().enumerate().take(run_pages) {
                wr64(b, s.rhash_off + 8 * j, *h);
            }
            seal_with(
                b,
                self.object_id,
                page_no,
                page_type,
                self.seed,
                k,
                codec,
                dict,
            );
        }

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
        if ILV {
            if let Some(i) = self.ilv.as_deref_mut() {
                i.done = 0;
                if let Some(w) = wait {
                    i.pending.push(w);
                }
            }
            // §I.2.2: the eager close, as a key page closes.
            self.ilv_eager_close();
        }
        Ok(())
    }

    /// IL3: marks the builder broken (a builder check failed, §I.4.1 step
    /// 7) and returns the error.
    #[cold]
    fn ilv_fail(&mut self, what: &str) -> Error {
        if let Some(i) = self.ilv.as_deref_mut() {
            i.broken = true;
        }
        invalid(format!("ILV builder check: {what}"))
    }

    /// IL3 (§I.4.3): appends a zeroed page to the ILV page buffer: a
    /// checked error, never a reallocation, when the buffer is full.
    /// Returns its index.
    fn ilv_push(&mut self) -> Result<usize> {
        let cap = self.ilv.as_deref().map_or(0, |i| i.cap);
        if self.pages.len() >= cap && !planted(Canary::IlvBufferGrows) {
            return Err(self.ilv_fail(&format!(
                "the page buffer passes its capacity of {cap} pages"
            )));
        }
        self.pages.resize_with(self.pages.len() + 1, zero_page);
        let len = self.pages.len();
        if let Some(i) = self.ilv.as_deref_mut() {
            i.peak = i.peak.max(len);
        }
        Ok(len - 1)
    }

    /// IL3 (§I.2.2, §I.4.1 step 2): the eager `max_back` close: when the
    /// stream's partial page `c` is more than `max_back` pages before `q`,
    /// the page the next key page takes, it is closed (zero pad, hash, the
    /// waiting key pages sealed).
    fn ilv_eager_close(&mut self) {
        if planted(Canary::IlvNoMaxBackClose) || planted(Canary::IlvLazyClose) {
            return;
        }
        let q = self.pages.len();
        if self
            .ilv
            .as_deref()
            .and_then(|i| i.partial.map(|c| (q - c.0) as u64 > i.max_back))
            .unwrap_or(false)
        {
            self.complete_partial();
        }
    }

    /// IL3: opens the next key page's slot (`add`), after the eager close;
    /// a partial page left more than `max_back` back is a checked error.
    fn ilv_open_slot(&mut self) -> Result<()> {
        self.ilv_eager_close();
        let q = self.pages.len();
        let far = self
            .ilv
            .as_deref()
            .and_then(|i| i.partial.map(|c| (q - c.0) as u64 > i.max_back))
            .unwrap_or(false);
        if far && !planted(Canary::IlvNoMaxBackClose) && !planted(Canary::IlvLazyClose) {
            return Err(
                self.ilv_fail("a partial page more than max_back pages behind an opening key page")
            );
        }
        let slot = self.ilv_push()?;
        self.slot = Some(slot);
        Ok(())
    }

    /// IL3 (§I.4.1 steps 2 and 3): appends an out-of-line value of the
    /// open key page to the stream. Its first one sets the range's start:
    /// in the partial page (`head > 0`, `base` that page) or on a fresh
    /// page after the key page (`head == 0`, `base = p + 1`). Each page is
    /// hashed as it completes.
    fn append_ilv(&mut self, value: &[u8]) -> Result<()> {
        let Some(slot) = self.slot else {
            return Err(self.ilv_fail("an out-of-line value with no open key page"));
        };
        if self.run_len == 0 {
            if planted(Canary::IlvLazyClose)
                && self
                    .ilv
                    .as_deref()
                    .and_then(|i| i.partial.map(|c| (slot - c.0) as u64 > i.max_back))
                    .unwrap_or(false)
            {
                // The POC's lazy close, at a key page's first value.
                self.complete_partial();
            }
            let base = self.base;
            // IL9 canary: a one-byte gap before a continued range (I6).
            let gap = usize::from(planted(Canary::IlvBuilderStreamGap));
            if let Some(i) = self.ilv.as_deref_mut() {
                match i.partial {
                    Some((c, used)) => {
                        i.head = used + gap;
                        i.base = base + c as u64;
                    }
                    None => {
                        i.head = 0;
                        i.base = base + slot as u64 + 1;
                    }
                }
                i.done = 0;
            }
        }
        let mut src = value;
        while !src.is_empty() {
            let (at, used) = match self.ilv.as_deref().and_then(|i| i.partial) {
                Some(p) => p,
                None => (self.ilv_push()?, 0),
            };
            let take = src.len().min(PAGE_SIZE - used);
            self.pages[at][used..used + take].copy_from_slice(&src[..take]);
            self.run_len += take;
            src = &src[take..];
            if let Some(i) = self.ilv.as_deref_mut() {
                i.partial = Some((at, used + take));
            }
            if used + take == PAGE_SIZE {
                self.complete_partial();
            }
        }
        Ok(())
    }

    /// IL3 (§I.4.1 step 5): the stream's partial page is complete (full,
    /// or zero-padded: its bytes past the stream are still the zeros it
    /// was made with): hashed (K1) into the open range's `rhash` when it is
    /// in that range, and into every key page waiting for it, which is
    /// then sealed.
    fn complete_partial(&mut self) {
        let k = self.kernels;
        let (object_id, seed, base) = (self.object_id, self.seed, self.base);
        let Some(i) = self.ilv.as_deref_mut() else {
            return;
        };
        let Some((at, used)) = i.partial.take() else {
            return;
        };
        if used < PAGE_SIZE && planted(Canary::IlvPadNonZero) {
            self.pages[at][PAGE_SIZE - 1] = 0xA5;
        }
        let h = k.xxh3_4096(&self.pages[at], SEED_FILE);
        for (slot, off) in i.pending.drain(..) {
            let b = &mut self.pages[slot];
            wr64(b, off, h);
            // The table stays below 2^32 pages (`add`).
            let page_no = (base + slot as u64) as u32;
            // Slice CB: the trailer `codec` and `dict` `close_page` wrote.
            let (codec, dict) = (b[T_CODEC], rd16(b, T_RESERVED));
            seal_with(b, object_id, page_no, PAGE_TYPE_DATA, seed, k, codec, dict);
        }
        if self.run_len > 0 {
            if let Some(r) = self.rhash.get_mut(i.done) {
                *r = h;
            }
            i.done += 1;
        }
    }

    /// IL3 (§I.2.4, §I.4.2): appends the closing key page's get-map record
    /// (logical page `p`, its range's `head` and `base`) to the map.
    fn ilv_record(&mut self, p: u32, head: usize, base: u64, has_run: bool) {
        let Some(i) = self.ilv.as_deref_mut() else {
            return;
        };
        if !has_run {
            i.map.push(0x00);
            return;
        }
        // (tag, x) in first-seen order; `slot_of[tag]` is the pair's index
        // plus one.
        let mut pairs = [(0u8, 0u8); MAX_ENTRIES];
        let mut count = 0usize;
        let mut slot_of = [0u16; 256];
        let mut off = head;
        // Slice CB (§I.8): a kind 5 value is out of line in the stream too.
        for e in self
            .open
            .iter()
            .filter(|e| matches!(e.vk, ValueKind::Run | ValueKind::PackedRun))
        {
            let (s, end) = (off, off + e.run_len);
            off = end;
            let (j0, j1) = (s / PAGE_SIZE, (end - 1) / PAGE_SIZE);
            // The farthest own page the value ends on (1 = the page after
            // the key page; 0 = the carried page).
            let last = (if head > 0 { j1 } else { j1 + 1 }) as u8;
            let carried = if head > 0 && j0 == 0 { 0x80 } else { 0 };
            let t = tag(key_hash(&self.keys[e.key_start..e.key_end]));
            match slot_of[usize::from(t)] {
                0 => {
                    pairs[count] = (t, carried | last);
                    count += 1;
                    slot_of[usize::from(t)] = count as u16;
                }
                n => {
                    let x = &mut pairs[usize::from(n) - 1].1;
                    *x = (*x & 0x80) | carried | (*x & 0x7F).max(last);
                }
            }
        }
        if count > 254 {
            i.map.push(0xFF);
            return;
        }
        let mut d = if head > 0 {
            (u64::from(p) - base) as u8
        } else {
            0
        };
        if head > 0 && planted(Canary::IlvWrongD) {
            d += 1;
        }
        i.map.reserve(2 + 2 * count);
        i.map.push(count as u8);
        i.map.push(d);
        for &(t, x) in &pairs[..count] {
            i.map.push(t);
            i.map.push(x);
        }
    }

    /// Closes the last group and appends the large region.
    /// `InvalidArgument` when no entry was added.
    ///
    /// After [`GroupBuilder::drain_closed`] (slice 038, streaming), the
    /// region's `pages` are only those not handed out yet (the last
    /// groups, then the large region) and `refs` only those not drained;
    /// the counts are the whole region's.
    pub fn finish(self) -> Result<GroupRegion> {
        let (id, seed, k) = (self.object_id, self.seed, self.kernels);
        let (mut region, large, _) = self.finish_split()?;
        region.pages.reserve_exact(region.large_pages as usize);
        large
            .write(region.group_pages, id, seed, k, &mut |p| {
                region.pages.extend_from_slice(p);
                Ok(())
            })
            .map_err(|e| e.error)?;
        Ok(region)
    }

    /// As [`GroupBuilder::finish`], with the large region returned apart:
    /// the region's `pages` are the group region's only. A streaming caller
    /// hands both to its sink ([`LargeRegion::write`]) without first copying
    /// them into one buffer (slice 038, ruling 6: no uncharged copy of the
    /// large region).
    ///
    /// IL3: under `Interleaved`, the stream's last page is zero-padded and
    /// the key pages waiting for it sealed (§I.4.1 step 6), and the get
    /// map's records are returned (empty under `Runs`).
    pub(crate) fn finish_split(mut self) -> Result<(GroupRegion, LargeRegion, Vec<u8>)> {
        if self.open.is_empty() {
            return Err(invalid("group builder: finish with no entries"));
        }
        let mut map = Vec::new();
        if self.ilv.is_some() {
            if self.ilv.as_deref().is_some_and(|i| i.broken) {
                return Err(Error::Poisoned);
            }
            self.close_page::<true>(false)?;
            self.complete_partial();
            if let Some(i) = self.ilv.as_deref_mut() {
                if !i.pending.is_empty() {
                    return Err(invalid(
                        "ILV builder check: a key page left unsealed at finish",
                    ));
                }
                map = std::mem::take(&mut i.map);
            }
        } else {
            self.close_page::<false>(false)?;
        }
        // `add` keeps both regions below 2^32 pages together.
        let group_pages = (self.base + self.pages.len() as u64) as u32;
        let large_pages = self.large.pages() as u32;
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
            map,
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
