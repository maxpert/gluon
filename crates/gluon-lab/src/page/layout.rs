//! The `GB2` data-page layout (design 03 §1.2, §1.3) and a checked view of
//! one page for the in-page search (§5.1 stage S8).
//!
//! The view parses the header once. [`PageView::parse`] checks, in constant
//! time, every header field the search relies on, and that the five section
//! offsets are the canonical ones for `n`, `seq_w`, `kheap_len` and
//! `vheap_len` and end inside the payload. From then on every column access
//! for `i < n` is in bounds by construction. Values read from the columns
//! (`kend`, `vend`, seq deltas, kind codes) are checked where they are used,
//! so a corrupt page yields `Corruption`, never a panic.
//!
//! [`PageView::validate`] adds the O(n) rules of §1.6 that a page-in from a
//! file needs (kinds bytes, monotone ends, heads ascending, hints, flags).

use std::cmp::Ordering;

use gluon_simd::Kernels;
use gluon_storage::key::{HEAD_PAD, Kind, MAX_SEQ, Seq, key_hash};
use gluon_storage::{Error, Result};

use super::{MAX_ENTRIES, MAX_KEY_LEN, PAGE_SIZE, PAYLOAD_END};

pub(crate) const LAYOUT_GB2: u8 = 0x02;
pub(crate) const KIND_DATA: u8 = 0x00;

pub(crate) const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
pub(crate) const FLAG_ALL_PLAIN: u16 = 1 << 1;
pub(crate) const FLAG_CONT_PREV: u16 = 1 << 2;
pub(crate) const FLAG_CONT_NEXT: u16 = 1 << 3;
pub(crate) const FLAG_HAS_TOMBSTONE: u16 = 1 << 4;
pub(crate) const FLAG_HAS_OVERFLOW: u16 = 1 << 5;
pub(crate) const FLAGS_KNOWN: u16 = 0x3F;

/// `kinds` byte, bit 7: same user key as the previous entry of the object.
pub(crate) const SAME_KEY: u8 = 0x80;
/// `kinds` byte, bit 6: always zero.
pub(crate) const KINDS_RESERVED: u8 = 0x40;

pub(crate) const HINTS_OFF: usize = 0x40;
pub(crate) const GROUPS_OFF: usize = 0x80;
pub(crate) const GROUP_SIZE: usize = 128;
/// Group-relative offsets of the tag, key-end and kinds lanes.
pub(crate) const G_TAGS: usize = 0x40;
pub(crate) const G_KEND: usize = 0x50;
pub(crate) const G_KINDS: usize = 0x70;

/// Trailer fields (§1.2).
pub(crate) const T_OBJECT_ID: usize = 0xFE8;
pub(crate) const T_PAGE_NO: usize = 0xFF0;
pub(crate) const T_PAGE_TYPE: usize = 0xFF4;
pub(crate) const T_CODEC: usize = 0xFF5;
pub(crate) const T_RESERVED: usize = 0xFF6;
pub(crate) const T_CHECKSUM: usize = 0xFF8;
pub(crate) const PAGE_TYPE_DATA: u8 = 1;

pub(crate) const HEAD_PAD_BYTES: [u8; 4] = HEAD_PAD.to_le_bytes();

pub(crate) fn corrupt(msg: &str) -> Error {
    Error::Corruption(format!("GB2 page: {msg}"))
}

pub(crate) fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

/// Smallest allowed width (0, 1, 2, 4 or 8 bytes) that holds `span`.
pub(crate) fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

/// Section offsets, all derived from four values, so a page has exactly one
/// valid layout. Inputs are at most 256 and 65,535, so nothing overflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Offsets {
    pub seq_off: usize,
    pub vend_off: usize,
    pub kheap_off: usize,
    pub vheap_off: usize,
    /// End of the value heap.
    pub end: usize,
}

pub(crate) fn offsets(n: usize, seq_w: usize, kheap_len: usize, vheap_len: usize) -> Offsets {
    let groups_end = GROUPS_OFF + n.div_ceil(16) * GROUP_SIZE;
    let (seq_off, after_seq) = if seq_w == 0 {
        (0, groups_end)
    } else {
        (groups_end, groups_end + n * seq_w)
    };
    let vend_off = align8(after_seq);
    let kheap_off = align8(vend_off + 2 * n);
    let vheap_off = align8(kheap_off + kheap_len);
    Offsets {
        seq_off,
        vend_off,
        kheap_off,
        vheap_off,
        end: vheap_off + vheap_len,
    }
}

#[inline]
fn le16(b: &[u8; PAGE_SIZE], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn le64(b: &[u8; PAGE_SIZE], at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

/// The 64-byte line at `at` (`at + 64 <= PAGE_SIZE`).
#[inline]
pub(crate) fn line64(b: &[u8; PAGE_SIZE], at: usize) -> &[u8; 64] {
    let (line, _) = b[at..]
        .split_first_chunk::<64>()
        .expect("callers pass at + 64 <= PAGE_SIZE");
    line
}

#[inline]
fn line16(b: &[u8; PAGE_SIZE], at: usize) -> &[u8; 16] {
    let (line, _) = b[at..]
        .split_first_chunk::<16>()
        .expect("callers pass at + 16 <= PAGE_SIZE");
    line
}

/// The order-preserving head of `rest` (D01 §6.1), exactly as
/// `gluon_storage::key::head` computes it, without the variable-length
/// copy (which compiles to a `memmove` call on the lookup path).
#[inline(always)]
pub(crate) fn head(rest: &[u8]) -> i32 {
    let v = match rest.first_chunk::<4>() {
        Some(c) => u32::from_be_bytes(*c),
        None => rest
            .iter()
            .enumerate()
            .fold(0u32, |v, (i, &b)| v | u32::from(b) << (24 - 8 * i)),
    };
    (v ^ 0x8000_0000) as i32
}

/// `Less`/`Equal`/`Greater` of `a` against `b`, bytewise, via `mismatch`.
#[inline]
pub(crate) fn cmp_bytes(k: &Kernels, a: &[u8], b: &[u8]) -> Ordering {
    let m = k.mismatch(a, b);
    match (a.get(m), b.get(m)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => a.len().cmp(&b.len()),
    }
}

/// Bits `lo..hi` set, for `lo <= hi <= 16`.
#[inline]
fn lane_mask(lo: usize, hi: usize) -> u32 {
    ((1u32 << hi) - 1) & !((1u32 << lo) - 1)
}

/// The needle's view after the page prefix: its head, valid-byte count and
/// the bytes past the head.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Needle<'k> {
    pub head: i32,
    pub valid: usize,
    pub suffix: &'k [u8],
}

/// Where the in-page search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Entry `i` is the newest visible version.
    Found(usize),
    /// The key's versions reach the end of the page, all above the
    /// snapshot, and continue on the next page (`CONT_NEXT`).
    Continue,
    /// No visible version of the key starts on or continues from this page.
    Miss,
}

/// A parsed, bounds-checked view of one `GB2` data page.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PageView<'a> {
    b: &'a [u8; PAGE_SIZE],
    pub n: usize,
    pub g: usize,
    pub cp: usize,
    pub flags: u16,
    pub seq_w: usize,
    pub seq_off: usize,
    pub vend_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub vheap_len: usize,
    pub seq_base: Seq,
    pub seq_max: Seq,
}

impl<'a> PageView<'a> {
    /// Constant-time header checks (§1.6): layout and kind bytes, known
    /// flags, `1 <= n <= 256`, `seq_w` canonical for the seq range,
    /// `seq_max <= MAX_SEQ`, `cp_len <= kheap_len`, and section offsets
    /// equal to the canonical ones, ending at or before `0xFE8`.
    #[inline]
    pub fn parse(b: &'a [u8; PAGE_SIZE]) -> Result<Self> {
        if b[0x00] != LAYOUT_GB2 || b[0x01] != KIND_DATA {
            return Err(corrupt("not a GB2 data page"));
        }
        let flags = le16(b, 0x02);
        if flags & !FLAGS_KNOWN != 0 {
            return Err(corrupt("unknown flags"));
        }
        if flags & FLAG_HAS_OVERFLOW != 0 {
            return Err(corrupt("overflow values are not supported by the spike"));
        }
        let n = usize::from(le16(b, 0x04));
        if !(1..=MAX_ENTRIES).contains(&n) {
            return Err(corrupt("entry count out of range"));
        }
        let cp = usize::from(le16(b, 0x06));
        let seq_w = usize::from(b[0x08]);
        let seq_base = le64(b, 0x18);
        let seq_max = le64(b, 0x20);
        if seq_base > seq_max || seq_max > MAX_SEQ || seq_width(seq_max - seq_base) != seq_w {
            return Err(corrupt("seq range does not match seq width"));
        }
        let kheap_len = usize::from(le16(b, 0x10));
        let vheap_len = usize::from(le16(b, 0x14));
        if cp > kheap_len {
            return Err(corrupt("common prefix longer than the key heap"));
        }
        let o = offsets(n, seq_w, kheap_len, vheap_len);
        if usize::from(le16(b, 0x0A)) != o.seq_off
            || usize::from(le16(b, 0x0C)) != o.vend_off
            || usize::from(le16(b, 0x0E)) != o.kheap_off
            || usize::from(le16(b, 0x12)) != o.vheap_off
            || o.end > PAYLOAD_END
        {
            return Err(corrupt("section offsets do not match the layout"));
        }
        Ok(PageView {
            b,
            n,
            g: n.div_ceil(16),
            cp,
            flags,
            seq_w,
            seq_off: o.seq_off,
            vend_off: o.vend_off,
            kheap_off: o.kheap_off,
            kheap_len,
            vheap_off: o.vheap_off,
            vheap_len,
            seq_base,
            seq_max,
        })
    }

    // Column access. `parse` checked that every section lies inside the
    // payload at its canonical offset, so for `grp < g` and `i < n` the
    // indices below are in bounds.

    #[inline]
    fn group_off(grp: usize) -> usize {
        GROUPS_OFF + grp * GROUP_SIZE
    }

    #[inline]
    pub fn hints(&self) -> &'a [u8; 64] {
        line64(self.b, HINTS_OFF)
    }

    #[inline]
    pub fn heads(&self, grp: usize) -> &'a [u8; 64] {
        line64(self.b, Self::group_off(grp))
    }

    #[inline]
    fn tags(&self, grp: usize) -> &'a [u8; 16] {
        line16(self.b, Self::group_off(grp) + G_TAGS)
    }

    #[inline]
    fn kend(&self, i: usize) -> usize {
        usize::from(le16(
            self.b,
            Self::group_off(i / 16) + G_KEND + 2 * (i % 16),
        ))
    }

    #[inline]
    pub fn kind_byte(&self, i: usize) -> u8 {
        self.b[Self::group_off(i / 16) + G_KINDS + i % 16]
    }

    #[inline]
    fn vend(&self, i: usize) -> usize {
        usize::from(le16(self.b, self.vend_off + 2 * i))
    }

    #[inline]
    fn kheap(&self) -> &'a [u8] {
        let b: &'a [u8; PAGE_SIZE] = self.b;
        &b[self.kheap_off..self.kheap_off + self.kheap_len]
    }

    #[inline]
    pub fn prefix(&self) -> &'a [u8] {
        &self.kheap()[..self.cp]
    }

    /// Stored head of entry `i`, as the `i32` lane value.
    #[inline]
    pub fn head_of(&self, i: usize) -> i32 {
        let at = Self::group_off(i / 16) + 4 * (i % 16);
        i32::from_le_bytes([self.b[at], self.b[at + 1], self.b[at + 2], self.b[at + 3]])
    }

    /// Valid head bytes of entry `i` (0..=4).
    #[inline]
    fn valid(&self, i: usize) -> Result<usize> {
        let pad = usize::from((self.kind_byte(i) >> 3) & 0x07);
        4usize
            .checked_sub(pad)
            .ok_or_else(|| corrupt("valid-byte count above 4"))
    }

    /// Key bytes of entry `i` past its head.
    #[inline]
    fn suffix(&self, i: usize) -> Result<&'a [u8]> {
        let start = if i == 0 { self.cp } else { self.kend(i - 1) };
        self.kheap()
            .get(start..self.kend(i))
            .ok_or_else(|| corrupt("key ends out of order or past the key heap"))
    }

    #[inline]
    pub fn seq(&self, i: usize) -> Result<Seq> {
        let w = self.seq_w;
        if w == 0 {
            return Ok(self.seq_base);
        }
        let at = self.seq_off + i * w;
        let b = self.b;
        // Fixed-size reads per width, so no variable-length copy.
        let delta = match w {
            1 => u64::from(b[at]),
            2 => u64::from(le16(b, at)),
            4 => u64::from(u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])),
            _ => le64(b, at),
        };
        if delta > self.seq_max - self.seq_base {
            return Err(corrupt("seq delta above seq_max"));
        }
        Ok(self.seq_base + delta)
    }

    #[inline]
    pub fn kind(&self, i: usize) -> Result<Kind> {
        Kind::from_u8(self.kind_byte(i) & 0x07).ok_or_else(|| corrupt("unknown entry kind"))
    }

    #[inline]
    pub fn value(&self, i: usize) -> Result<&'a [u8]> {
        let b: &'a [u8; PAGE_SIZE] = self.b;
        let vheap = &b[self.vheap_off..self.vheap_off + self.vheap_len];
        let start = if i == 0 { 0 } else { self.vend(i - 1) };
        vheap
            .get(start..self.vend(i))
            .ok_or_else(|| corrupt("value ends out of order or past the value heap"))
    }

    /// Entry `i`'s full user key, decoded (for building fences; not on the
    /// lookup path).
    pub fn key(&self, i: usize) -> Result<Vec<u8>> {
        let valid = self.valid(i)?;
        let suffix = self.suffix(i)?;
        let hb = (self.head_of(i) as u32 ^ 0x8000_0000).to_be_bytes();
        let mut key = Vec::with_capacity(self.cp + valid + suffix.len());
        key.extend_from_slice(self.prefix());
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(suffix);
        Ok(key)
    }

    /// Splits `key` against the page prefix. `Err(Less)` when `key` sorts
    /// before every entry of the page, `Err(Greater)` when after.
    #[inline]
    pub fn needle<'k>(
        &self,
        key: &'k [u8],
        k: &Kernels,
    ) -> std::result::Result<Needle<'k>, Ordering> {
        let p = self.prefix();
        let m = k.mismatch(key, p);
        if m < p.len() {
            return Err(match key.get(m) {
                Some(&x) if x > p[m] => Ordering::Greater,
                _ => Ordering::Less,
            });
        }
        let rest = &key[p.len()..];
        let valid = rest.len().min(4);
        Ok(Needle {
            head: head(rest),
            valid,
            suffix: &rest[valid..],
        })
    }

    /// Order of entry `i` against the needle, given equal heads: the
    /// valid-byte counts decide first (a shorter rest is a prefix of the
    /// longer one), then the suffixes.
    #[inline]
    fn cmp_tied(&self, i: usize, nd: &Needle<'_>, k: &Kernels) -> Result<Ordering> {
        let v = self.valid(i)?;
        if v != nd.valid {
            return Ok(v.cmp(&nd.valid));
        }
        Ok(cmp_bytes(k, self.suffix(i)?, nd.suffix))
    }

    /// Order of entry `i`'s user key against `key`.
    #[inline]
    pub fn cmp_key(&self, i: usize, key: &[u8], k: &Kernels) -> Result<Ordering> {
        let nd = match self.needle(key, k) {
            Ok(nd) => nd,
            // `key` sorts before every entry, so entry `i` is greater.
            Err(o) => return Ok(o.reverse()),
        };
        match self.head_of(i).cmp(&nd.head) {
            Ordering::Equal => self.cmp_tied(i, &nd, k),
            o => Ok(o),
        }
    }

    #[inline]
    fn key_equals(&self, i: usize, nd: &Needle<'_>, k: &Kernels) -> Result<bool> {
        Ok(self.head_of(i) == nd.head && self.cmp_tied(i, nd, k)? == Ordering::Equal)
    }

    /// Index of the first entry whose user key equals the needle. Ranks the
    /// needle's head over the hints and then the group heads (`rank16_i32`),
    /// filters the tie run with tags (`match16_u8`) and verifies the key
    /// bytes (`mismatch`). The run is followed into later groups while it
    /// fills a group to its end (E-M1).
    #[inline]
    fn find_key(&self, nd: &Needle<'_>, t: u8, k: &Kernels) -> Result<Option<usize>> {
        let (lt, _) = k.rank16_i32(self.hints(), nd.head);
        let mut grp = lt as usize;
        if grp >= self.g {
            return Ok(None);
        }
        let n = self.n;
        let (mut lt, mut le) = k.rank16_i32(self.heads(grp), nd.head);
        loop {
            let base = 16 * grp;
            let end = (base + le as usize).min(n);
            let start = (base + lt as usize).min(end);
            if start < end {
                let mut m = u32::from(k.match16_u8(self.tags(grp), t))
                    & lane_mask(start - base, end - base);
                while m != 0 {
                    let i = base + m.trailing_zeros() as usize;
                    if self.key_equals(i, nd, k)? {
                        return Ok(Some(i));
                    }
                    m &= m - 1;
                }
            }
            if le < 16 || grp + 1 >= self.g {
                return Ok(None);
            }
            grp += 1;
            lt = 0;
            le = k.rank16_i32(self.heads(grp), nd.head).1;
        }
    }

    /// Walks the key's run from entry `i` (whose key is the needle) to the
    /// newest version with `seq <= snapshot`.
    #[inline]
    fn walk(&self, mut i: usize, snapshot: Seq) -> Result<Step> {
        if self.seq_max <= snapshot {
            return Ok(Step::Found(i));
        }
        loop {
            if self.seq(i)? <= snapshot {
                return Ok(Step::Found(i));
            }
            i += 1;
            if i >= self.n {
                return Ok(if self.flags & FLAG_CONT_NEXT != 0 {
                    Step::Continue
                } else {
                    Step::Miss
                });
            }
            if self.kind_byte(i) & SAME_KEY == 0 {
                return Ok(Step::Miss);
            }
        }
    }

    /// The in-page search on the page where the lookup starts.
    #[inline]
    pub fn search(&self, key: &[u8], t: u8, snapshot: Seq, k: &Kernels) -> Result<Step> {
        let Ok(nd) = self.needle(key, k) else {
            return Ok(Step::Miss);
        };
        match self.find_key(&nd, t, k)? {
            None => Ok(Step::Miss),
            Some(i) => self.walk(i, snapshot),
        }
    }

    /// The search on a page the key's run continues onto: entry 0 holds the
    /// key (`CONT_PREV`), so no key bytes are compared.
    #[inline]
    pub fn search_continued(&self, snapshot: Seq) -> Result<Step> {
        if self.flags & FLAG_CONT_PREV == 0 || self.kind_byte(0) & SAME_KEY == 0 {
            return Err(corrupt(
                "CONT_NEXT page followed by a page without CONT_PREV",
            ));
        }
        self.walk(0, snapshot)
    }

    /// The O(n) rules of §1.6 for a data page read from a file: kinds bytes
    /// (known code, head count <= 4, bit 6 zero), `kend` and `vend`
    /// non-decreasing and inside their heaps, keys at most 1,024 bytes,
    /// heads ascending, hints and padding lanes, seq deltas in range, and the
    /// flags `HAS_TOMBSTONE`, `ALL_PLAIN`, and `SAME_KEY` on entry 0 exactly
    /// when `CONT_PREV`. `UNIQUE_KEYS` is checked against the `SAME_KEY`
    /// bits of entries 1 and later.
    pub fn validate(&self) -> Result<()> {
        let (mut any_same, mut all_plain, mut tomb) = (false, true, false);
        let (mut kprev, mut vprev, mut hprev) = (self.cp, 0usize, i32::MIN);
        for i in 0..self.n {
            let kb = self.kind_byte(i);
            let code = kb & 0x07;
            let pad = (kb >> 3) & 0x07;
            if kb & KINDS_RESERVED != 0 || pad > 4 {
                return Err(corrupt("bad kinds byte"));
            }
            let kind = self.kind(i)?;
            tomb |= kind == Kind::Tombstone;
            all_plain &= code == Kind::Value as u8 && pad == 0;
            if i > 0 {
                any_same |= kb & SAME_KEY != 0;
            }
            let (kend, vend) = (self.kend(i), self.vend(i));
            if kend < kprev || kend > self.kheap_len || vend < vprev || vend > self.vheap_len {
                return Err(corrupt("key or value ends out of order"));
            }
            if self.cp + 4 - usize::from(pad) + (kend - kprev) > MAX_KEY_LEN {
                return Err(corrupt("key longer than 1,024 bytes"));
            }
            if pad > 0 && kend != kprev {
                return Err(corrupt("short key with suffix bytes"));
            }
            let h = self.head_of(i);
            if h < hprev {
                return Err(corrupt("heads not ascending"));
            }
            (kprev, vprev, hprev) = (kend, vend, h);
            self.seq(i)?;
        }
        if kprev != self.kheap_len || vprev != self.vheap_len {
            return Err(corrupt("heaps not filled exactly"));
        }
        for j in 0..16 {
            let want = if j < self.g {
                let last = (16 * j + 15).min(self.n - 1);
                self.head_of(last).to_le_bytes()
            } else {
                HEAD_PAD_BYTES
            };
            if self.hints()[4 * j..4 * j + 4] != want {
                return Err(corrupt("hint does not match its group"));
            }
        }
        for lane in self.n..16 * self.g {
            if self.head_of(lane) != HEAD_PAD || self.kend(lane) != self.kheap_len {
                return Err(corrupt("unused lane not padded"));
            }
        }
        let flag = |f: u16| self.flags & f != 0;
        if flag(FLAG_HAS_TOMBSTONE) != tomb
            || flag(FLAG_ALL_PLAIN) != all_plain
            || flag(FLAG_UNIQUE_KEYS) == any_same
            || flag(FLAG_CONT_PREV) != (self.kind_byte(0) & SAME_KEY != 0)
        {
            return Err(corrupt("flags do not match the entries"));
        }
        Ok(())
    }
}

/// Checks the trailer of a page read as `page_no` of an object, and the
/// page checksum (§1.2). The spike has no store uuid or nonce, so the seed
/// is fixed (`key_hash`, XXH3-64 with `SEED_TABLE`) and `object_id` is 0.
pub(crate) fn verify_trailer(b: &[u8; PAGE_SIZE], page_no: u32) -> Result<()> {
    if le64(b, T_CHECKSUM) != page_checksum(b) {
        return Err(corrupt("checksum mismatch"));
    }
    let got_no = u32::from_le_bytes([
        b[T_PAGE_NO],
        b[T_PAGE_NO + 1],
        b[T_PAGE_NO + 2],
        b[T_PAGE_NO + 3],
    ]);
    if le64(b, T_OBJECT_ID) != 0
        || got_no != page_no
        || b[T_PAGE_TYPE] != PAGE_TYPE_DATA
        || b[T_CODEC] != 0
        || le16(b, T_RESERVED) != 0
    {
        return Err(corrupt("trailer does not name this page"));
    }
    Ok(())
}

/// XXH3-64 over bytes `0x000..0xFF8` (spike seed: see [`verify_trailer`]).
pub(crate) fn page_checksum(b: &[u8; PAGE_SIZE]) -> u64 {
    key_hash(&b[..T_CHECKSUM])
}

#[cfg(test)]
mod tests {
    #[test]
    fn head_matches_storage_head() {
        let mut keys: Vec<Vec<u8>> = vec![vec![]];
        for len in 1..=6usize {
            for fill in [0x00u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
                let mut k: Vec<u8> = (0..len as u8).map(|i| fill.wrapping_add(i)).collect();
                keys.push(k.clone());
                k.reverse();
                keys.push(k);
            }
        }
        for k in keys {
            assert_eq!(super::head(&k), gluon_storage::key::head(&k), "{k:02x?}");
        }
    }
}
