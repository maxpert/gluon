//! The group builder (design 04 §1.4, §1.5): scalar code.
//!
//! The open key page keeps its keys back to back in one buffer and one
//! fixed-size record per entry, its value heap and its run buffer. Its
//! `cp_len` and the sum of its key suffixes are kept up to date, so the
//! derived layout with one more entry (close rule 1) costs O(1) unless the
//! entry shortens the common prefix.

use std::cmp::Ordering;

use crate::coding::{SEED_FILE, xxh3};
use crate::error::Result;
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, Seq, key_hash, tag};

use super::canary::Canary;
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

/// The `GB2` group builder (§1.4, §1.5): scalar code.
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

    /// The group region so far, and one ref per key page.
    pages: Vec<PageBuf>,
    refs: Vec<GroupRef>,

    /// The open key page: its entries, keys, value heap and run buffer.
    open: Vec<Pending>,
    keys: Vec<u8>,
    vheap: Vec<u8>,
    run: Vec<u8>,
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
}

impl GroupBuilder {
    /// `InvalidArgument` when `config` is out of range.
    pub fn new(config: BuilderConfig, object: ObjectIdentity) -> Result<GroupBuilder> {
        config.validate()?;
        let cutoffs = config.cutoffs()?;
        Ok(GroupBuilder {
            config,
            cutoffs,
            object_id: object.object_id,
            seed: object.seed(),
            pages: Vec::new(),
            refs: Vec::new(),
            open: Vec::with_capacity(MAX_ENTRIES),
            keys: Vec::new(),
            vheap: Vec::new(),
            run: Vec::new(),
            seq_min: 0,
            seq_max: 0,
            cp: 0,
            suffix_sum: 0,
            max_run_value: 0,
            last_key: Vec::new(),
            last_seq: None,
            large: Vec::new(),
            large_dirs: Vec::new(),
        })
    }

    /// As [`GroupBuilder::new`], building with `kernels` (slice 035: K1,
    /// K10 to K13). Every level gives the same bytes. Tests use this to
    /// force a SIMD level.
    pub fn with_kernels(
        config: BuilderConfig,
        object: ObjectIdentity,
        kernels: &'static gluon_simd::Kernels,
    ) -> Result<GroupBuilder> {
        let _ = (config, object, kernels);
        unimplemented!("slice 035: GroupBuilder::with_kernels")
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
        let vk = match kind {
            Kind::Tombstone => ValueKind::Tombstone,
            // Canary: an old version classed by `C`, not `O`.
            Kind::Value => self
                .cutoffs
                .class(value.len(), same_key && !planted(Canary::OldVersionInline))?,
        };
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
        let room = u32::MAX as usize - 2 * (1 + super::MAX_RUN_PAGES);
        if self.pages.len() > room || self.large.len() + large_add > room - self.pages.len() {
            return Err(invalid("group builder: the table passes 2^32 pages"));
        }
        // §1.4: any single entry fits a fresh group. Unreachable for
        // validated input; checked before the open page is closed.
        let fresh = Sections::derive(
            1,
            0,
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

        // Append to the open page.
        match vk {
            ValueKind::Inline => self.vheap.extend_from_slice(value),
            ValueKind::Run => {
                self.run.extend_from_slice(value);
                // Canary: pad each run value to a page.
                self.run.resize(self.run.len() + run_add - value.len(), 0);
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
        Ok(())
    }

    /// Run bytes a `RunValue` of `len` bytes adds: `len`, or with the
    /// `PadRunValues` canary, up to the next page boundary.
    fn run_bytes(&self, len: usize) -> usize {
        if planted(Canary::PadRunValues) {
            (self.run.len() + len).div_ceil(PAGE_SIZE) * PAGE_SIZE - self.run.len()
        } else {
            len
        }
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
        let run_len = self.run.len() + run_add;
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
        let s = Sections::derive(
            n,
            seq_width(span),
            run_len > 0,
            kheap_len,
            self.vheap.len() + vheap_add,
            run_len.div_ceil(PAGE_SIZE),
        );
        !s.fits()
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
            !self.run.is_empty(),
            self.cp + self.suffix_sum,
            self.vheap.len(),
            self.run.len().div_ceil(PAGE_SIZE),
        );
        // While rule 5 can still apply to the group, the run share is over
        // R × 4,096 bytes.
        let sv = self.config.small_value_max;
        let run_limit = if sv > 0 && !self.run.is_empty() && self.max_run_value <= sv {
            self.config.run_cap_pages * PAGE_SIZE
        } else {
            MAX_RUN_BYTES
        };
        let payload = 100 * s.end >= p * PAYLOAD_END && !planted(Canary::DropFillPayload);
        let run = 100 * self.run.len() >= p * run_limit && !planted(Canary::DropFillRun);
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
            let h = xxh3(self.large[start..].as_flattened(), SEED_FILE);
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

    /// Writes the open key page and its run pages, and starts a new page.
    /// `cont_next`: the next entry has `SAME_KEY`.
    ///
    /// The run's last page is zero-filled, `rhash` computed, the key page
    /// written with its checksum, then the run pages (§1.4).
    fn close_page(&mut self, cont_next: bool) {
        let n = self.open.len();
        let cp = self.cp;
        let kheap_len = cp + self.suffix_sum;
        let run_pages = self.run.len().div_ceil(PAGE_SIZE);
        let has_run = !self.run.is_empty();
        let seq_base = self.seq_min;
        let seq_w = seq_width(self.seq_max - seq_base);
        let s = Sections::derive(n, seq_w, has_run, kheap_len, self.vheap.len(), run_pages);
        debug_assert!(s.fits(), "the open page always fits");
        // `add` keeps the group region below 2^32 pages.
        let page_no = self.pages.len() as u32;
        let es = &self.open;
        let first = &self.keys[es[0].key_start..es[0].key_end];

        let mut page = [0u8; PAGE_SIZE];
        let b = &mut page;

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

        // Header. Every value fits its field: n ≤ 256, offsets and lengths
        // below 4,072, run_pages ≤ 64.
        b[H_LAYOUT] = LAYOUT_GB2;
        b[H_KIND] = KIND_KEY_PAGE;
        wr16(b, H_FLAGS, flags);
        wr16(b, H_N, n as u16);
        wr16(b, H_CP_LEN, cp as u16);
        b[H_SEQ_W] = seq_w as u8;
        b[H_ILEVEL] = 0;
        wr16(b, H_SEQ_OFF, s.seq_off as u16);
        wr16(b, H_VEND_OFF, s.vend_off as u16);
        wr16(b, H_KHEAP_OFF, s.kheap_off as u16);
        wr16(b, H_KHEAP_LEN, kheap_len as u16);
        wr16(b, H_VHEAP_OFF, s.vheap_off as u16);
        wr16(b, H_VHEAP_LEN, self.vheap.len() as u16);
        wr16(b, H_RUN_PAGES, run_pages as u16);
        wr64(b, H_SEQ_BASE, seq_base);
        wr64(b, H_SEQ_MAX, self.seq_max);
        wr32(b, H_AUX, 0);
        wr16(b, H_REND_OFF, s.rend_off as u16);
        wr16(b, H_RHASH_OFF, s.rhash_off as u16);
        let p16 = cp.min(16);
        b[H_PREFIX16..H_PREFIX16 + p16].copy_from_slice(&first[..p16]);

        // Hints, and the padding of unused lanes: heads FF FF FF 7F, tags 0,
        // kend = kheap_len, kinds 0.
        let g = n.div_ceil(16);
        for j in 0..16 {
            let at = HINTS_OFF + 4 * j;
            let h = if j < g {
                let last = &es[(16 * j + 15).min(n - 1)];
                stored_head(&self.keys[last.key_start + cp..last.key_end])
            } else {
                HEAD_PAD_BYTES
            };
            b[at..at + 4].copy_from_slice(&h);
        }
        for lane in n..16 * g {
            let go = GROUPS_OFF + GROUP_SIZE * (lane / 16);
            let li = lane % 16;
            b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&HEAD_PAD_BYTES);
            wr16(b, go + G_KEND + 2 * li, kheap_len as u16);
        }

        // Entries: lanes, seq column, vend, rend, key heap.
        b[s.kheap_off..s.kheap_off + cp].copy_from_slice(&first[..cp]);
        let mut kpos = cp;
        let mut vpos = 0usize;
        let mut rpos = 0usize;
        for (i, e) in es.iter().enumerate() {
            let key = &self.keys[e.key_start..e.key_end];
            let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
            let li = i % 16;
            let rest = &key[cp..];
            let valid = rest.len().min(4);
            b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&stored_head(rest));
            b[go + G_TAGS + li] = tag(key_hash(key));
            let suffix = &rest[valid..];
            b[s.kheap_off + kpos..s.kheap_off + kpos + suffix.len()].copy_from_slice(suffix);
            kpos += suffix.len();
            wr16(b, go + G_KEND + 2 * li, kpos as u16);
            b[go + G_KINDS + li] =
                e.vk as u8 | (((4 - valid) as u8) << 3) | if e.same_key { SAME_KEY } else { 0 };
            if seq_w > 0 {
                let d = (e.seq - seq_base).to_le_bytes();
                let at = s.seq_off + i * seq_w;
                b[at..at + seq_w].copy_from_slice(&d[..seq_w]);
            }
            vpos += e.vheap_len;
            wr16(b, s.vend_off + 2 * i, vpos as u16);
            rpos += e.run_len;
            if has_run {
                wr32(b, s.rend_off + 4 * i, rpos as u32);
            }
        }
        debug_assert_eq!(kpos, kheap_len);
        debug_assert_eq!(vpos, self.vheap.len());
        debug_assert_eq!(rpos, self.run.len());
        b[s.vheap_off..s.vheap_off + self.vheap.len()].copy_from_slice(&self.vheap);

        // Run pages: zero-filled past the run's end, hashed into rhash.
        let run_start = self.pages.len() + 1;
        self.pages.reserve(1 + run_pages);
        self.pages.push([0u8; PAGE_SIZE]);
        for (j, chunk) in self.run.chunks(PAGE_SIZE).enumerate() {
            let mut rp = [0u8; PAGE_SIZE];
            rp[..chunk.len()].copy_from_slice(chunk);
            wr64(b, s.rhash_off + 8 * j, xxh3(&rp, SEED_FILE));
            self.pages.push(rp);
        }
        seal(b, self.object_id, page_no, PAGE_TYPE_DATA, self.seed);
        debug_assert_eq!(self.pages.len(), run_start + run_pages);
        self.pages[run_start - 1] = page;

        let last = &es[n - 1];
        self.refs.push(GroupRef {
            page: page_no,
            run: run_pages as u8,
            front: s.vheap_off.div_ceil(64) as u8,
            last_key: self.keys[last.key_start..last.key_end].to_vec(),
            last_seq: last.seq,
        });

        // Start a new page; the buffers keep their capacity.
        self.open.clear();
        self.keys.clear();
        self.vheap.clear();
        self.run.clear();
        self.cp = 0;
        self.suffix_sum = 0;
        self.max_run_value = 0;
    }

    /// Closes the last group and appends the large region.
    /// `InvalidArgument` when no entry was added.
    pub fn finish(mut self) -> Result<GroupRegion> {
        if self.open.is_empty() {
            return Err(invalid("group builder: finish with no entries"));
        }
        self.close_page(false);
        // `add` keeps both regions below 2^32 pages together.
        let group_pages = self.pages.len() as u32;
        let large_pages = self.large.len() as u32;
        for &d in &self.large_dirs {
            let page_no = group_pages + d as u32;
            seal(
                &mut self.large[d],
                self.object_id,
                page_no,
                PAGE_TYPE_LARGE_DIR,
                self.seed,
            );
        }
        let key_pages = self.refs.len() as u32;
        let mut pages = self.pages;
        pages.append(&mut self.large);
        Ok(GroupRegion {
            pages,
            key_pages,
            group_pages,
            large_pages,
            refs: self.refs,
        })
    }
}
