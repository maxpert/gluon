//! The builder of the index pages of one level.
//!
//! The open page keeps its keys back to back in one buffer, one fixed-size
//! record per entry, and its value heap. Its `cp_len` and the sum of its key
//! suffixes are kept up to date, so the derived layout with one more entry
//! (close rule 1) costs O(1) unless the entry shortens the common prefix.
//!
//! A page is written when it closes, with the kernels of `gluon_simd::page`:
//! K10 builds each group's heads, K11 the `kend` and `vend` columns as prefix
//! sums, K12 the seq column, K13 the key heap and value heap, and K1 seals it
//! (4,088 bytes). Every level writes the same bytes.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use crate::error::Result;
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq};
use crate::table_base::pages::{
    ObjectIdentity, PAGE_SIZE, PAYLOAD_END, PageBuf, common_prefix, put16, put32, put64, seal,
};

use super::index::{KIND_INDEX_PAGE, PAGE_TYPE_INDEX};
use super::layout::*;
use super::{INDEX_VALUE_MAX, IndexPageRef, MAX_ENTRIES, TIE_MIN_FILL, invalid};

/// One entry of the open page.
#[derive(Debug, Clone, Copy)]
struct Pending {
    /// The key is `keys[key_start..key_end]` of the open page.
    key_start: usize,
    key_end: usize,
    seq: Seq,
    same_key: bool,
    /// Bytes of its value in the value heap.
    vheap_len: usize,
}

/// Packs the entries of one index level, added in internal order (user key
/// ascending, then seq descending), into pages. Every byte is fixed by the
/// entry stream, the level, the first page's number and the [`ObjectIdentity`].
#[derive(Debug)]
pub(crate) struct IndexPageBuilder {
    level: u8,
    object_id: u64,
    seed: u64,
    kernels: &'static Kernels,

    /// The closed pages not yet handed out by [`IndexPageBuilder::drain_closed`],
    /// and one ref per closed page. `pages[0]` is logical page `base`.
    pages: Vec<PageBuf>,
    refs: Vec<IndexPageRef>,
    base: u64,

    /// The open page: its entries, keys and value heap, and its first child
    /// (its `aux`).
    open: Vec<Pending>,
    keys: Vec<u8>,
    vheap: Vec<u8>,
    aux: u32,
    seq_min: Seq,
    seq_max: Seq,
    /// `cp_len` of the open page (common prefix of its first and last key)
    /// and the sum of its key suffixes past `cp_len` and the head bytes.
    cp: usize,
    suffix_sum: usize,

    /// The last entry added, for the order check and `SAME_KEY`.
    last_key: Vec<u8>,
    last_seq: Option<Seq>,
}

impl IndexPageBuilder {
    /// A builder of the index pages at `level`, the first at logical page
    /// `first_page`.
    pub(crate) fn new(
        object: ObjectIdentity,
        kernels: &'static Kernels,
        level: u8,
        first_page: u32,
    ) -> IndexPageBuilder {
        IndexPageBuilder {
            level,
            object_id: object.object_id,
            seed: object.seed(),
            kernels,
            pages: Vec::new(),
            refs: Vec::new(),
            base: u64::from(first_page),
            open: Vec::with_capacity(MAX_ENTRIES),
            keys: Vec::new(),
            vheap: Vec::new(),
            aux: 0,
            seq_min: 0,
            seq_max: 0,
            cp: 0,
            suffix_sum: 0,
            last_key: Vec::new(),
            last_seq: None,
        }
    }

    /// The pages closed and not yet handed out.
    pub(crate) fn closed_pages(&self) -> usize {
        self.pages.len()
    }

    /// Hands the closed pages to `out` as one slice, in logical order, and
    /// drops them. An error from `out` is returned; the builder must not be
    /// used after it.
    pub(crate) fn drain_closed(
        &mut self,
        out: &mut dyn FnMut(&[PageBuf]) -> Result<()>,
    ) -> Result<()> {
        if self.pages.is_empty() {
            return Ok(());
        }
        out(&self.pages)?;
        self.base += self.pages.len() as u64;
        self.pages.clear();
        Ok(())
    }

    /// The refs of the pages closed since the last call, in key order.
    pub(crate) fn drain_refs(&mut self) -> std::vec::Drain<'_, IndexPageRef> {
        self.refs.drain(..)
    }

    /// The bytes the builder's buffers hold, used or not, and the page it
    /// writes next.
    pub(crate) fn buffered_bytes(&self) -> u64 {
        let pages = (self.pages.capacity() + 1) as u64 * PAGE_SIZE as u64;
        let ref_keys: usize = self.refs.iter().map(|r| r.last_key.capacity()).sum();
        pages
            + (self.keys.capacity()
                + self.vheap.capacity()
                + self.last_key.capacity()
                + self.open.capacity() * size_of::<Pending>()
                + self.refs.capacity() * size_of::<IndexPageRef>()
                + ref_keys) as u64
    }

    /// Appends the separator `(key, seq)` of the child at logical page `child`,
    /// with its index value (5 bytes at level 0, empty above). Entries arrive in
    /// internal order. `InvalidArgument` for a key over 1,024 bytes, a value
    /// over 5 bytes, a seq above `MAX_SEQ`, or an entry out of internal order; a
    /// rejected entry leaves the builder unchanged.
    pub(crate) fn add(&mut self, key: &[u8], seq: Seq, value: &[u8], child: u32) -> Result<()> {
        // Every check runs before any state changes.
        if key.len() > MAX_KEY_LEN {
            return Err(invalid(format!(
                "index builder: key of {} bytes is above {MAX_KEY_LEN}",
                key.len()
            )));
        }
        if value.len() > INDEX_VALUE_MAX {
            return Err(invalid(format!(
                "index builder: value of {} bytes is above {INDEX_VALUE_MAX}",
                value.len()
            )));
        }
        if seq > MAX_SEQ {
            return Err(invalid(format!(
                "index builder: seq {seq} is above MAX_SEQ"
            )));
        }
        let same_key = match self.last_seq {
            None => false,
            Some(ls) => match self.last_key.as_slice().cmp(key) {
                Ordering::Less => false,
                Ordering::Equal if seq < ls => true,
                _ => {
                    return Err(invalid(format!(
                        "index builder: entry ({:02x?}, {seq}) is not after ({:02x?}, {ls}) \
                         in internal order",
                        &key[..key.len().min(32)],
                        &self.last_key[..self.last_key.len().min(32)]
                    )));
                }
            },
        };
        // The open page and the one after it have a u32 number.
        if self.base + self.pages.len() as u64 + 1 > u64::from(u32::MAX) {
            return Err(invalid("index builder: the table passes 2^32 pages"));
        }

        if !self.open.is_empty() && self.closes_before(key, seq, value.len()) {
            self.close_page(same_key);
        }

        // Any single entry fits a fresh page.
        self.vheap.extend_from_slice(value);
        if self.open.is_empty() {
            self.seq_min = seq;
            self.seq_max = seq;
            self.cp = key.len();
            self.suffix_sum = 0;
            self.aux = child;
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
            same_key,
            vheap_len: value.len(),
        });
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.last_seq = Some(seq);
        Ok(())
    }

    /// Closes the open page. Returns the pages and refs not yet handed out.
    pub(crate) fn finish(mut self) -> (Vec<PageBuf>, Vec<IndexPageRef>) {
        if !self.open.is_empty() {
            self.close_page(false);
        }
        (self.pages, self.refs)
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

    /// Whether the open (non-empty) page closes before the entry: the three
    /// close rules.
    fn closes_before(&self, key: &[u8], seq: Seq, value_len: usize) -> bool {
        let n = self.open.len() + 1;
        // Rule 2: n would pass 256.
        if n > MAX_ENTRIES {
            return true;
        }
        // Rule 3: the tie rule, on a page that is full enough.
        let cp = self.cp.min(common_prefix(self.first_key(), key));
        if self.open.len() >= 16 && self.cp - cp > 4 && self.tie_gates() {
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
        let vheap_len = self.vheap.len() + value_len;
        !Sections::derive(n, seq_width(span), kheap_len, vheap_len).fits()
    }

    /// Whether the open page is full enough for the tie rule: its bytes or its
    /// entries reach [`TIE_MIN_FILL`] percent.
    fn tie_gates(&self) -> bool {
        let n = self.open.len();
        let s = self.sections();
        100 * s.end >= TIE_MIN_FILL * PAYLOAD_END || 100 * n >= TIE_MIN_FILL * MAX_ENTRIES
    }

    /// The open page's sections.
    fn sections(&self) -> Sections {
        Sections::derive(
            self.open.len(),
            seq_width(self.seq_max - self.seq_min),
            self.cp + self.suffix_sum,
            self.vheap.len(),
        )
    }

    /// Writes the open page and starts a new one. `cont_next`: the next entry
    /// has `SAME_KEY`.
    fn close_page(&mut self, cont_next: bool) {
        let k = self.kernels;
        let n = self.open.len();
        let cp = self.cp;
        let kheap_len = cp + self.suffix_sum;
        let seq_base = self.seq_min;
        let seq_w = seq_width(self.seq_max - seq_base);
        let s = self.sections();
        debug_assert!(s.fits(), "the open page always fits");
        // `add` keeps page numbers below 2^32.
        let page_no = (self.base + self.pages.len() as u64) as u32;

        let es = &self.open;
        let keys = &self.keys;
        let first = &keys[es[0].key_start..es[0].key_end];
        let mut page: PageBuf = [0u8; PAGE_SIZE];
        let b = &mut page;

        // Flags.
        let mut flags = 0u16;
        if es[0].same_key {
            flags |= FLAG_CONT_PREV;
        }
        if cont_next {
            flags |= FLAG_CONT_NEXT;
        }

        // Header; what is not written is 0. Every value fits its field: n ≤ 256,
        // offsets and lengths below 4,072.
        b[H_LAYOUT] = LAYOUT_GB2;
        b[H_KIND] = KIND_INDEX_PAGE;
        put16(b, H_FLAGS, flags);
        put16(b, H_N, n as u16);
        put16(b, H_CP_LEN, cp as u16);
        b[H_SEQ_W] = seq_w as u8;
        b[H_ILEVEL] = self.level;
        put16(b, H_SEQ_OFF, s.seq_off as u16);
        put16(b, H_VEND_OFF, s.vend_off as u16);
        put16(b, H_KHEAP_OFF, s.kheap_off as u16);
        put16(b, H_KHEAP_LEN, kheap_len as u16);
        put16(b, H_VHEAP_OFF, s.vheap_off as u16);
        put16(b, H_VHEAP_LEN, self.vheap.len() as u16);
        put64(b, H_SEQ_BASE, seq_base);
        put64(b, H_SEQ_MAX, self.seq_max);
        put32(b, H_AUX, self.aux);
        let p16 = cp.min(16);
        b[H_PREFIX16..H_PREFIX16 + p16].copy_from_slice(&first[..p16]);

        // The columns' inputs. Suffixes are at most 1,020 bytes and values at
        // most 5: each fits.
        let mut klen = [0u16; MAX_ENTRIES];
        let mut vlen = [0u16; MAX_ENTRIES];
        let mut seqs = [0u64; MAX_ENTRIES];
        for (i, e) in es.iter().enumerate() {
            klen[i] = suffix_len(&keys[e.key_start..e.key_end], cp) as u16;
            vlen[i] = e.vheap_len as u16;
            seqs[i] = e.seq;
        }

        // Groups: heads by K10, kend by K11, kinds per entry. The unused lanes
        // of the last group get the padding head (K10), kinds 0 (the page is
        // zeroed), and kend = kheap_len. The reserved bytes stay 0.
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
                b[go + G_KINDS + li] =
                    (((4 - v) as u8) << 3) | if e.same_key { SAME_KEY } else { 0 };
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
                put16(b, go + G_KEND + 2 * li, v);
            }
        }
        for j in g..16 {
            b[HINTS_OFF + 4 * j..HINTS_OFF + 4 * j + 4].copy_from_slice(&HEAD_PAD_BYTES);
        }

        // The seq column (K12); vend (K11).
        if seq_w > 0 {
            k.seq_column(
                &seqs[..n],
                seq_base,
                seq_w,
                &mut b[s.seq_off..s.seq_off + n * seq_w],
            );
        }
        let mut vend = [0u16; MAX_ENTRIES];
        k.prefix_sum_u16(&vlen[..n], 0, &mut vend[..n]);
        for (i, v) in vend[..n].iter().enumerate() {
            put16(b, s.vend_off + 2 * i, *v);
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

        seal(b, self.object_id, page_no, PAGE_TYPE_INDEX, self.seed, k);

        let last = &es[n - 1];
        self.refs.push(IndexPageRef {
            page: page_no,
            last_key: keys[last.key_start..last.key_end].to_vec(),
            last_seq: last.seq,
        });
        self.pages.push(page);

        // Start a new page; the buffers keep their capacity.
        self.open.clear();
        self.keys.clear();
        self.vheap.clear();
        self.cp = 0;
        self.suffix_sum = 0;
    }
}
