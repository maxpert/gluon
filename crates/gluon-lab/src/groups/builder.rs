//! The group builder (design 04 §1.4, §1.5).
//!
//! Plain scalar code, written for clarity: G1 uses it as an oracle.

use gluon_storage::key::{MAX_SEQ, key_hash, tag};
use gluon_storage::{Error, Result};
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::layout::*;
use super::{
    Cutoffs, DIR_ENTRIES, GroupRef, GroupTable, Kind, LARGE_VALUE_MAX, MAX_RUN_BYTES, PAGE_SIZE,
    PAGE_TYPE_DATA, PAGE_TYPE_LARGE_DIR, PAYLOAD_END, Page, SEED_FILE, SEGMENT_SIZE, Seq,
    TableMeta, ValueKind, object_seed,
};

/// One entry of the open key page.
#[derive(Debug)]
struct Pending {
    key: Vec<u8>,
    seq: Seq,
    vk: ValueKind,
    same_key: bool,
    /// Bytes this entry adds to the value heap (inline value or 16-byte
    /// large reference) and to the run.
    vheap_len: usize,
    run_len: usize,
}

/// Packs entries, added in internal order (user key ascending, then seq
/// descending), into groups and a large region.
///
/// Every byte is fixed by the entry stream, `(C, O)`, `object_id` and
/// `nonce` (§1.4). The key page closes before an entry when the page with
/// it (`rend` column and `rhash` included) would pass 4,072 bytes, when `n`
/// would pass 256, when design 03's tie rule fires, or when the run would
/// pass 64 pages.
#[derive(Debug)]
pub struct GroupBuilder {
    cutoffs: Cutoffs,
    object_id: u64,
    nonce: u64,
    seed: u64,

    /// The group region so far, and one fence entry per key page.
    pages: Vec<Page>,
    fence: Vec<GroupRef>,

    /// The open key page: its entries, value heap and run buffer.
    open: Vec<Pending>,
    vheap: Vec<u8>,
    run: Vec<u8>,
    seq_min: Seq,
    seq_max: Seq,
    /// `cp_len` of the open page (common prefix of its first and last key)
    /// and the sum of its key suffixes past `cp_len` and the head bytes.
    cp: usize,
    suffix_sum: usize,

    /// The last entry added, for the order check and `SAME_KEY`.
    last: Option<(Vec<u8>, Seq)>,

    /// The large region, and which of its pages are directory pages (their
    /// trailers name the final logical page, known at `finish`).
    large: Vec<Page>,
    large_dirs: Vec<usize>,

    tie_min_fill: TieMinFill,
}

/// When design 03's tie rule (close a page of 16 or more entries before an
/// entry that would shorten `cp_len` by more than 4 bytes) applies.
///
/// Not in design 04: a lab parameter for the P3 review, which found that the
/// rule leaves key pages with runs one entity wide on hierarchical keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TieMinFill {
    /// The spec's rule: whenever the page holds 16 or more entries.
    Always,
    /// Only once the page is at least this many percent full (1..=100); see
    /// `GroupBuilder::tie_applies` for how fill is measured.
    AtLeast(u8),
    /// Never.
    Off,
}

/// Bytes of key `key`'s suffix under prefix length `cp`: what follows the
/// prefix and the (up to) 4 head bytes.
fn suffix_len(key: &[u8], cp: usize) -> usize {
    (key.len() - cp).saturating_sub(4)
}

impl GroupBuilder {
    pub fn new(cutoffs: Cutoffs, object_id: u64, nonce: u64) -> GroupBuilder {
        GroupBuilder {
            cutoffs,
            object_id,
            nonce,
            seed: object_seed(object_id, nonce),
            pages: Vec::new(),
            fence: Vec::new(),
            open: Vec::new(),
            vheap: Vec::new(),
            run: Vec::new(),
            seq_min: 0,
            seq_max: 0,
            cp: 0,
            suffix_sum: 0,
            last: None,
            large: Vec::new(),
            large_dirs: Vec::new(),
            tie_min_fill: TieMinFill::Always,
        }
    }

    /// Sets when design 03's tie rule applies (lab parameter for the P3
    /// review; [`TieMinFill::Always`] is the spec's rule and the default).
    pub fn with_tie_min_fill(mut self, t: TieMinFill) -> GroupBuilder {
        self.tie_min_fill = t;
        self
    }

    /// Reserves room for `pages` more group-region pages, so that a large
    /// build does not reallocate (a peak-memory aid for `p3`).
    pub fn reserve_pages(&mut self, pages: usize) {
        self.pages.reserve(pages);
    }

    /// Appends one entry. `InvalidArgument` for a key over 1,024 bytes, a
    /// value over 67,108,864 bytes, a tombstone with a value, a seq above
    /// `MAX_SEQ`, or an entry out of internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        // Validate everything before any state changes.
        if key.len() > MAX_KEY_LEN {
            return Err(invalid(format!(
                "key of {} bytes is above {MAX_KEY_LEN}",
                key.len()
            )));
        }
        if value.len() > LARGE_VALUE_MAX {
            return Err(invalid(format!(
                "value of {} bytes is above {LARGE_VALUE_MAX}",
                value.len()
            )));
        }
        if kind == Kind::Tombstone && !value.is_empty() {
            return Err(invalid("a tombstone with a value".to_string()));
        }
        if seq > MAX_SEQ {
            return Err(invalid(format!("seq {seq} is above MAX_SEQ")));
        }
        let same_key = match &self.last {
            None => false,
            Some((lk, ls)) => match lk.as_slice().cmp(key) {
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal if seq < *ls => true,
                _ => {
                    return Err(invalid(format!(
                        "entry ({key:02x?}, {seq}) is not after ({lk:02x?}, {ls}) in internal order"
                    )));
                }
            },
        };
        let vk = match kind {
            Kind::Tombstone => ValueKind::Tombstone,
            Kind::Value => self.cutoffs.class(value.len(), same_key)?,
        };
        if vk == ValueKind::Large && u32::try_from(self.large.len()).is_err() {
            return Err(invalid("the large region is full".to_string()));
        }

        // Value-heap and run bytes of this entry.
        let (vheap_len, run_len) = match vk {
            ValueKind::Inline => (value.len(), 0),
            ValueKind::Large => (LARGE_REF_LEN, 0),
            ValueKind::Run => (0, value.len()),
            ValueKind::Tombstone => (0, 0),
        };

        if !self.open.is_empty() && !self.fits(key, seq, vheap_len, run_len) {
            self.close_page(same_key);
        }
        if self.open.is_empty() && !self.fits(key, seq, vheap_len, run_len) {
            // §1.4: any single entry fits a fresh group; unreachable for
            // validated input.
            return Err(invalid(format!(
                "entry ({key:02x?}, {seq}) does not fit a fresh key page"
            )));
        }

        // Append to the open page.
        match vk {
            ValueKind::Inline => self.vheap.extend_from_slice(value),
            ValueKind::Run => self.run.extend_from_slice(value),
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
            self.suffix_sum = suffix_len(key, self.cp);
        } else {
            self.seq_min = self.seq_min.min(seq);
            self.seq_max = self.seq_max.max(seq);
            let cp = self.cp.min(common_prefix(&self.open[0].key, key));
            if cp != self.cp {
                self.cp = cp;
                self.suffix_sum = self.open.iter().map(|e| suffix_len(&e.key, cp)).sum();
            }
            self.suffix_sum += suffix_len(key, self.cp);
        }
        self.open.push(Pending {
            key: key.to_vec(),
            seq,
            vk,
            same_key,
            vheap_len,
            run_len,
        });
        self.last = Some((key.to_vec(), seq));
        Ok(())
    }

    /// Whether the open page can take the entry (§1.4's four close rules).
    fn fits(&self, key: &[u8], seq: Seq, vheap_add: usize, run_add: usize) -> bool {
        let n = self.open.len() + 1;
        if n > MAX_ENTRIES {
            return false;
        }
        let (cp, suffix_sum) = match self.open.first() {
            None => (key.len(), 0),
            Some(first) => {
                let cp = self.cp.min(common_prefix(&first.key, key));
                // Tie rule (design 03 §1.3): a page of 16 or more entries
                // closes before an entry that would shorten cp_len by more
                // than 4 bytes, once the page is `tie_min_fill` full.
                if self.open.len() >= 16 && self.cp - cp > 4 && self.tie_applies() {
                    return false;
                }
                let sum = if cp == self.cp {
                    self.suffix_sum
                } else {
                    self.open.iter().map(|e| suffix_len(&e.key, cp)).sum()
                };
                (cp, sum)
            }
        };
        let kheap_len = cp + suffix_sum + suffix_len(key, cp);
        let vheap_len = self.vheap.len() + vheap_add;
        let run_len = self.run.len() + run_add;
        if run_len > MAX_RUN_BYTES {
            return false;
        }
        let (lo, hi) = if self.open.is_empty() {
            (seq, seq)
        } else {
            (self.seq_min.min(seq), self.seq_max.max(seq))
        };
        let s = Sections::derive(
            n,
            seq_width(hi - lo),
            run_len > 0,
            kheap_len,
            vheap_len,
            run_len.div_ceil(PAGE_SIZE),
        );
        s.fits()
    }

    /// Whether the open page is full enough for the tie rule to apply.
    ///
    /// The fill of a page is the largest of its three capacity shares:
    /// payload bytes used (the derived layout's end over 4,072), run bytes
    /// over 262,144, and `n` over 256. It is the share of whichever close
    /// rule the page is nearest to.
    fn tie_applies(&self) -> bool {
        let pct = match self.tie_min_fill {
            TieMinFill::Always => return true,
            TieMinFill::Off => return false,
            TieMinFill::AtLeast(p) => usize::from(p),
        };
        let n = self.open.len();
        let s = Sections::derive(
            n,
            seq_width(self.seq_max - self.seq_min),
            !self.run.is_empty(),
            self.cp + self.suffix_sum,
            self.vheap.len(),
            self.run.len().div_ceil(PAGE_SIZE),
        );
        100 * s.end >= pct * PAYLOAD_END
            || 100 * self.run.len() >= pct * MAX_RUN_BYTES
            || 100 * n >= pct * MAX_ENTRIES
    }

    /// Builds one large extent (§1.5): directory pages, then each 64 KiB
    /// segment zero-padded to whole pages. Returns the 16-byte reference.
    fn append_large(&mut self, value: &[u8]) -> [u8; LARGE_REF_LEN] {
        let first_page = self.large.len() as u32;
        let segments: Vec<&[u8]> = value.chunks(SEGMENT_SIZE).collect();
        let dir_pages = segments.len().div_ceil(DIR_ENTRIES);
        let dir_start = self.large.len();
        for d in 0..dir_pages {
            self.large.push(Page::zeroed());
            self.large_dirs.push(dir_start + d);
        }
        let mut entries = Vec::with_capacity(8 * segments.len());
        for (j, seg) in segments.iter().enumerate() {
            let pages = seg.len().div_ceil(PAGE_SIZE);
            let mut padded = vec![0u8; pages * PAGE_SIZE];
            padded[..seg.len()].copy_from_slice(seg);
            let h = xxh3_64_with_seed(&padded, SEED_FILE);
            entries.extend_from_slice(&h.to_le_bytes());
            wr64(
                self.large[dir_start + j / DIR_ENTRIES].bytes_mut(),
                8 * (j % DIR_ENTRIES),
                h,
            );
            for chunk in padded.chunks(PAGE_SIZE) {
                let mut p = Page::zeroed();
                p.bytes_mut().copy_from_slice(chunk);
                self.large.push(p);
            }
        }
        let mut r = [0u8; LARGE_REF_LEN];
        r[0..4].copy_from_slice(&first_page.to_le_bytes());
        r[4..8].copy_from_slice(&(value.len() as u32).to_le_bytes());
        r[8..16].copy_from_slice(&xxh3_64_with_seed(&entries, SEED_FILE).to_le_bytes());
        r
    }

    /// Writes the open key page and its run pages, and starts a new page.
    /// `cont_next`: the next entry has `SAME_KEY`.
    fn close_page(&mut self, cont_next: bool) {
        let es = std::mem::take(&mut self.open);
        let vheap = std::mem::take(&mut self.vheap);
        let run = std::mem::take(&mut self.run);
        let n = es.len();
        let cp = self.cp;
        let kheap_len = cp + self.suffix_sum;
        let run_pages = run.len().div_ceil(PAGE_SIZE);
        let has_run = !run.is_empty();
        let seq_base = self.seq_min;
        let span = self.seq_max - seq_base;
        let seq_w = seq_width(span);
        let s = Sections::derive(n, seq_w, has_run, kheap_len, vheap.len(), run_pages);
        let page_no = self.pages.len() as u32;

        let mut page = Page::zeroed();
        let b = page.bytes_mut();

        // Flags.
        let mut flags = 0u16;
        if es[1..].iter().all(|e| !e.same_key) {
            flags |= FLAG_UNIQUE_KEYS;
        }
        if es
            .iter()
            .all(|e| e.vk == ValueKind::Inline && e.key.len() - cp >= 4)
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
        wr16(b, H_VHEAP_LEN, vheap.len() as u16);
        wr16(b, H_RUN_PAGES, run_pages as u16);
        wr64(b, H_SEQ_BASE, seq_base);
        wr64(b, H_SEQ_MAX, self.seq_max);
        wr32(b, H_AUX, 0);
        wr16(b, H_REND_OFF, s.rend_off as u16);
        wr16(b, H_RHASH_OFF, s.rhash_off as u16);
        let p16 = cp.min(16);
        b[H_PREFIX16..H_PREFIX16 + p16].copy_from_slice(&es[0].key[..p16]);

        // Hints, and the padding of unused lanes: heads FF FF FF 7F, tags 0,
        // kend = kheap_len, kinds 0.
        let g = n.div_ceil(16);
        for j in 0..16 {
            let at = HINTS_OFF + 4 * j;
            let h = if j < g {
                let last = (16 * j + 15).min(n - 1);
                stored_head(&es[last].key[cp..])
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
        b[s.kheap_off..s.kheap_off + cp].copy_from_slice(&es[0].key[..cp]);
        let mut kpos = cp;
        let mut vpos = 0usize;
        let mut rpos = 0usize;
        for (i, e) in es.iter().enumerate() {
            let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
            let li = i % 16;
            let rest = &e.key[cp..];
            let valid = rest.len().min(4);
            b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&stored_head(rest));
            b[go + G_TAGS + li] = tag(key_hash(&e.key));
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
        debug_assert_eq!(vpos, vheap.len());
        b[s.vheap_off..s.vheap_off + vheap.len()].copy_from_slice(&vheap);

        // Run pages: zero-filled past the run's end, hashed into rhash.
        let mut run_pages_out = Vec::with_capacity(run_pages);
        for (j, chunk) in run.chunks(PAGE_SIZE).enumerate() {
            let mut rp = Page::zeroed();
            rp.bytes_mut()[..chunk.len()].copy_from_slice(chunk);
            wr64(
                b,
                s.rhash_off + 8 * j,
                xxh3_64_with_seed(rp.bytes(), SEED_FILE),
            );
            run_pages_out.push(rp);
        }

        seal(b, self.object_id, page_no, PAGE_TYPE_DATA, self.seed);

        let last = &es[n - 1];
        self.fence.push(GroupRef {
            page: page_no,
            run: run_pages as u8,
            front: s.vheap_off.div_ceil(64) as u8,
            last_key: last.key.clone(),
            last_seq: last.seq,
        });
        self.pages.push(page);
        self.pages.extend(run_pages_out);
    }

    /// Closes the last group, appends the large region and returns the
    /// table. `InvalidArgument` when no entry was added.
    pub fn finish(mut self) -> Result<GroupTable> {
        if self.open.is_empty() {
            return Err(invalid("finish with no entries".to_string()));
        }
        self.close_page(false);
        let group_pages = u32::try_from(self.pages.len())
            .map_err(|_| invalid("the group region passes 2^32 pages".to_string()))?;
        let large_pages = u32::try_from(self.large.len())
            .ok()
            .filter(|l| group_pages.checked_add(*l).is_some())
            .ok_or_else(|| invalid("the table passes 2^32 pages".to_string()))?;
        for &d in &self.large_dirs {
            let page_no = group_pages + d as u32;
            seal(
                self.large[d].bytes_mut(),
                self.object_id,
                page_no,
                PAGE_TYPE_LARGE_DIR,
                self.seed,
            );
        }
        let key_pages = self.fence.len() as u32;
        let mut pages = self.pages;
        pages.extend(self.large);
        Ok(GroupTable {
            pages,
            meta: TableMeta {
                object_id: self.object_id,
                nonce: self.nonce,
                cutoffs: self.cutoffs,
                key_pages,
                group_pages,
                large_pages,
            },
            fence: self.fence,
        })
    }
}

fn invalid(msg: String) -> Error {
    Error::InvalidArgument(format!("group builder: {msg}"))
}
