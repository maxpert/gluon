//! Page builder: sorted entries into `GB2` data pages (design 03 §1.3).

use gluon_simd::Kernels;
use gluon_storage::key::{MAX_SEQ, key_hash, tag};
use gluon_storage::{Error, Result};

use super::layout::{
    FLAG_ALL_PLAIN, FLAG_CONT_NEXT, FLAG_CONT_PREV, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS, G_KEND,
    G_KINDS, G_TAGS, GROUP_SIZE, GROUPS_OFF, HEAD_PAD_BYTES, HINTS_OFF, KIND_DATA, LAYOUT_GB2,
    PAGE_TYPE_DATA, SAME_KEY, T_CHECKSUM, T_PAGE_NO, T_PAGE_TYPE, head, offsets, page_checksum,
    seq_width,
};
use super::{
    FenceIndex, Kind, MAX_ENTRIES, MAX_KEY_LEN, MAX_VALUE_LEN, PAYLOAD_END, Page, PageSet, Seq,
};

/// Running key-heap size, kept exact as `cp_len` shrinks (as M0's `GB1`
/// builder does).
///
/// Each key contributes `max(0, rest - 4)` suffix bytes, where
/// `rest = key.len() - cp`. Keys arrive sorted, so `cp` (the common prefix
/// of the first and last key) only shrinks. Rests below 4 are bucketed so a
/// shrink is O(1).
#[derive(Debug, Default, Clone, Copy)]
struct HeapAcc {
    short: [usize; 4],
    long_n: usize,
    long_sum: usize,
}

impl HeapAcc {
    fn push(&mut self, rest: usize) {
        if rest >= 4 {
            self.long_n += 1;
            self.long_sum += rest - 4;
        } else {
            self.short[rest] += 1;
        }
    }

    /// The accumulator after every rest grows by `d` (cp shrank by `d`).
    fn shifted(&self, d: usize) -> HeapAcc {
        if d == 0 {
            return *self;
        }
        let mut out = HeapAcc {
            short: [0; 4],
            long_n: self.long_n,
            long_sum: self.long_sum + self.long_n * d,
        };
        for (r, &c) in self.short.iter().enumerate() {
            let r2 = r + d;
            if r2 >= 4 {
                out.long_n += c;
                out.long_sum += c * (r2 - 4);
            } else {
                out.short[r2] += c;
            }
        }
        out
    }
}

/// The entries of the page being filled, in flat columns.
#[derive(Debug, Default)]
struct Open {
    keys: Vec<u8>,
    key_ends: Vec<usize>,
    values: Vec<u8>,
    value_ends: Vec<usize>,
    seqs: Vec<Seq>,
    /// `kind | SAME_KEY`; the head count is added when the page is encoded.
    kinds: Vec<u8>,
    tags: Vec<u8>,
    cp: usize,
    acc: HeapAcc,
    seq_min: Seq,
    seq_max: Seq,
    /// Entry 0 continues the previous page's last user key.
    cont_prev: bool,
}

impl Open {
    fn len(&self) -> usize {
        self.key_ends.len()
    }

    fn key(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.key_ends[i - 1] };
        &self.keys[start..self.key_ends[i]]
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.key_ends.clear();
        self.values.clear();
        self.value_ends.clear();
        self.seqs.clear();
        self.kinds.clear();
        self.tags.clear();
        self.cp = 0;
        self.acc = HeapAcc::default();
        self.seq_min = 0;
        self.seq_max = 0;
        self.cont_prev = false;
    }
}

/// Packs entries, added in internal order (user key ascending, then seq
/// descending), into 4 KiB `GB2` data pages, and builds the fence index.
///
/// Builder rules from design 03 §1.3: a page closes when the next entry
/// does not fit in the 4,072-byte payload or `n` would pass 256, or by the
/// tie rule. Page `i` gets `page_no = i`.
#[derive(Debug)]
pub struct PageBuilder {
    pages: Vec<Page>,
    open: Open,
    /// The last user key added, and its seq (order checks, `SAME_KEY`).
    last_key: Vec<u8>,
    last_seq: Option<Seq>,
    kernels: &'static Kernels,
}

impl Default for PageBuilder {
    fn default() -> Self {
        PageBuilder::new()
    }
}

impl PageBuilder {
    pub fn new() -> Self {
        PageBuilder {
            pages: Vec::new(),
            open: Open::default(),
            last_key: Vec::new(),
            last_seq: None,
            kernels: gluon_simd::kernels(),
        }
    }

    /// Appends one entry. Keys are at most 1,024 bytes; values are inline
    /// and below 2 KiB.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        if key.len() > MAX_KEY_LEN {
            return Err(Error::InvalidArgument(format!(
                "key of {} bytes (at most {MAX_KEY_LEN})",
                key.len()
            )));
        }
        if value.len() > MAX_VALUE_LEN {
            return Err(Error::InvalidArgument(format!(
                "value of {} bytes (inline values are at most {MAX_VALUE_LEN})",
                value.len()
            )));
        }
        if kind == Kind::Tombstone && !value.is_empty() {
            return Err(Error::InvalidArgument("tombstone with a value".into()));
        }
        if seq > MAX_SEQ {
            return Err(Error::InvalidArgument(format!("seq {seq} above MAX_SEQ")));
        }
        let same = match self.last_seq {
            None => false,
            Some(last_seq) => {
                let same = self.last_key.as_slice() == key;
                if !(self.last_key.as_slice() < key || (same && seq < last_seq)) {
                    return Err(Error::InvalidArgument(
                        "entries out of internal order (key ascending, seq descending)".into(),
                    ));
                }
                same
            }
        };

        if self.open.len() > 0 {
            let lcp = self.kernels.mismatch(self.open.key(0), key);
            let cp = lcp.min(self.open.cp);
            let n = self.open.len();
            let mut acc = self.open.acc.shifted(self.open.cp - cp);
            acc.push(key.len() - cp);
            let seq_w = seq_width(self.open.seq_max.max(seq) - self.open.seq_min.min(seq));
            let end = offsets(
                n + 1,
                seq_w,
                cp + acc.long_sum,
                self.open.values.len() + value.len(),
            )
            .end;
            let tie_rule = n >= 16 && cp + 4 < self.open.cp;
            if end > PAYLOAD_END || n + 1 > MAX_ENTRIES || tie_rule {
                self.close(same);
            }
        }

        let o = &mut self.open;
        if o.len() == 0 {
            o.cp = key.len();
            o.seq_min = seq;
            o.seq_max = seq;
            o.cont_prev = same;
        } else {
            let lcp = self.kernels.mismatch(o.key(0), key);
            let cp = lcp.min(o.cp);
            o.acc = o.acc.shifted(o.cp - cp);
            o.cp = cp;
            o.seq_min = o.seq_min.min(seq);
            o.seq_max = o.seq_max.max(seq);
        }
        o.acc.push(key.len() - o.cp);
        let t = match (same, o.tags.last()) {
            (true, Some(&t)) => t,
            _ => tag(key_hash(key)),
        };
        o.keys.extend_from_slice(key);
        o.key_ends.push(o.keys.len());
        o.values.extend_from_slice(value);
        o.value_ends.push(o.values.len());
        o.seqs.push(seq);
        o.kinds.push(kind as u8 | if same { SAME_KEY } else { 0 });
        o.tags.push(t);

        if !same {
            self.last_key.clear();
            self.last_key.extend_from_slice(key);
        }
        self.last_seq = Some(seq);
        Ok(())
    }

    /// Encodes the open page; `cont_next` says whether the next entry has
    /// the same user key as its last one.
    fn close(&mut self, cont_next: bool) {
        let page_no = self.pages.len() as u32;
        self.pages.push(Page::zeroed());
        let page = self.pages.last_mut().expect("just pushed");
        encode(&self.open, cont_next, page_no, &mut page.bytes);
        self.open.clear();
    }

    /// Closes the last page and returns the pages with their fence index.
    /// A builder with no entries is an `InvalidArgument` error.
    pub fn finish(mut self) -> Result<PageSet> {
        if self.open.len() == 0 {
            return Err(Error::InvalidArgument("no entries".into()));
        }
        self.close(false);
        let fences = FenceIndex::build(&self.pages);
        Ok(PageSet {
            pages: self.pages,
            fences,
        })
    }
}

/// Writes the open page's entries into `b` (all zero on entry), with the
/// §1.3 layout and the §1.2 trailer.
fn encode(o: &Open, cont_next: bool, page_no: u32, b: &mut [u8; super::PAGE_SIZE]) {
    let n = o.len();
    debug_assert!((1..=MAX_ENTRIES).contains(&n));
    let cp = o.cp;
    let kheap_len = cp + o.acc.long_sum;
    let vheap_len = o.values.len();
    let seq_w = seq_width(o.seq_max - o.seq_min);
    let off = offsets(n, seq_w, kheap_len, vheap_len);
    debug_assert!(off.end <= PAYLOAD_END);
    let g = n.div_ceil(16);
    let put16 = |b: &mut [u8; super::PAGE_SIZE], at: usize, v: usize| {
        b[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
    };

    b[0x00] = LAYOUT_GB2;
    b[0x01] = KIND_DATA;
    put16(b, 0x04, n);
    put16(b, 0x06, cp);
    b[0x08] = seq_w as u8;
    put16(b, 0x0A, off.seq_off);
    put16(b, 0x0C, off.vend_off);
    put16(b, 0x0E, off.kheap_off);
    put16(b, 0x10, kheap_len);
    put16(b, 0x12, off.vheap_off);
    put16(b, 0x14, vheap_len);
    b[0x18..0x20].copy_from_slice(&o.seq_min.to_le_bytes());
    b[0x20..0x28].copy_from_slice(&o.seq_max.to_le_bytes());

    for j in g..16 {
        b[HINTS_OFF + 4 * j..HINTS_OFF + 4 * j + 4].copy_from_slice(&HEAD_PAD_BYTES);
    }
    let last_grp = GROUPS_OFF + (g - 1) * GROUP_SIZE;
    for lane in (n - 16 * (g - 1))..16 {
        b[last_grp + 4 * lane..last_grp + 4 * lane + 4].copy_from_slice(&HEAD_PAD_BYTES);
        put16(b, last_grp + G_KEND + 2 * lane, kheap_len);
    }

    let kheap = off.kheap_off;
    b[kheap..kheap + cp].copy_from_slice(&o.keys[..cp]);
    let mut kpos = cp;
    let (mut unique, mut plain, mut tomb) = (true, true, false);
    for i in 0..n {
        let key = o.key(i);
        let rest = &key[cp..];
        let valid = rest.len().min(4);
        let stored = head(rest).to_le_bytes();
        let kb = o.kinds[i];
        if i > 0 {
            unique &= kb & SAME_KEY == 0;
        }
        plain &= kb & 0x07 == Kind::Value as u8 && valid == 4;
        tomb |= kb & 0x07 == Kind::Tombstone as u8;

        let suffix = &rest[valid..];
        b[kheap + kpos..kheap + kpos + suffix.len()].copy_from_slice(suffix);
        kpos += suffix.len();

        let (grp, lane) = (i / 16, i % 16);
        let go = GROUPS_OFF + grp * GROUP_SIZE;
        b[go + 4 * lane..go + 4 * lane + 4].copy_from_slice(&stored);
        b[go + G_TAGS + lane] = o.tags[i];
        put16(b, go + G_KEND + 2 * lane, kpos);
        b[go + G_KINDS + lane] = kb | (((4 - valid) as u8) << 3);
        if lane == 15 || i == n - 1 {
            b[HINTS_OFF + 4 * grp..HINTS_OFF + 4 * grp + 4].copy_from_slice(&stored);
        }
        if seq_w > 0 {
            let d = (o.seqs[i] - o.seq_min).to_le_bytes();
            let at = off.seq_off + i * seq_w;
            b[at..at + seq_w].copy_from_slice(&d[..seq_w]);
        }
        put16(b, off.vend_off + 2 * i, o.value_ends[i]);
    }
    debug_assert_eq!(kpos, kheap_len);
    b[off.vheap_off..off.end].copy_from_slice(&o.values);

    let flags = if unique { FLAG_UNIQUE_KEYS } else { 0 }
        | if plain { FLAG_ALL_PLAIN } else { 0 }
        | if o.cont_prev { FLAG_CONT_PREV } else { 0 }
        | if cont_next { FLAG_CONT_NEXT } else { 0 }
        | if tomb { FLAG_HAS_TOMBSTONE } else { 0 };
    b[0x02..0x04].copy_from_slice(&flags.to_le_bytes());

    b[T_PAGE_NO..T_PAGE_NO + 4].copy_from_slice(&page_no.to_le_bytes());
    b[T_PAGE_TYPE] = PAGE_TYPE_DATA;
    let sum = page_checksum(b);
    b[T_CHECKSUM..T_CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
}
