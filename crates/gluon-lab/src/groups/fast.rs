//! Spike P4: the SIMD read path over `GB2` key pages (design 04 §1.3).
//!
//! P3's [`super::Reader`] parses and verifies a whole key page per read and
//! allocates every key. It is the oracle. This module is the fast path that
//! P4 times against it:
//!
//! - **Point get** ([`get`]): the fence search with `rank16_i32` over the
//!   first key of every key page (P1's [`FenceIndex`], node-local heads),
//!   then the in-page search on the key page: `rank16_i32` over the hints
//!   and over one group's heads, a tag probe with `match16_u8` over that
//!   group's 16 tags, the head compare, then `mismatch` on the key heap.
//!   The value is read from the value heap (inline) or from the group's run
//!   at `rend[i-1]..rend[i]` (key-only pages), and copied into the caller's
//!   buffer.
//! - **Scan** ([`scan`]): seek, then walk the key pages; decide which
//!   entries are visible (and pass the filter) from the key pages alone,
//!   then fetch exactly those values (selective fetch) or whole groups.
//!
//! A `GB2` key page is design 03's page with three more columns (`rend`,
//! `rhash` and the run), so [`KeyView`] is P1's `PageView` with design 04's
//! section rule ([`Sections`]); the hints, heads, tags, `kend` and `kinds`
//! lanes are at P1's offsets, and P1's `head` and `cmp_bytes` are reused.
//!
//! Every search takes an explicit [`Kernels`] table: `Kernels::for_level(
//! SimdLevel::Scalar)` is the scalar version, the oracle of the SIMD one.
//! Scans also take a `simd` switch for the visibility masks: `true` builds
//! 16-lane masks over the `kinds` and seq columns, `false` decides entry by
//! entry.
//!
//! Pages come from a [`Src`]: [`MemSrc`] for pages held in memory (cached
//! frames, as P1: the frames passed verification at page-in, so a lookup
//! parses the header but does not recompute the checksum), and
//! `FileSrc` (module `frames`) for pages read from a file through a small
//! page cache.
//!
//! Corrupt pages give `Error::Corruption`, never a panic: [`PageHead::decode`]
//! checks in constant time every header field the search relies on and that
//! the section offsets are the derived ones, so every column access for
//! `i < n` is in bounds; values read from the columns are checked where
//! they are used.
//!
//! **Spike P4b** removes the per-operation overheads P4's profiles showed,
//! on both layouts alike:
//!
//! - **Decoded views.** A key page's header is decoded and checked once,
//!   when the page becomes resident: [`ViewSrc::new`] for a fully cached
//!   table, admission for `FileSrc`. The [`PageView`] (header fields plus a
//!   copy of the 64-byte hint line, 128 bytes) is kept beside the frame, and
//!   a lookup builds its [`KeyView`] from it without touching the page's
//!   header line. [`MemSrc`] keeps P4's parse-per-access path.
//! - **`loc` in one load.** `rend[i-1]` and `rend[i]` (and `vend[i-1]`,
//!   `vend[i]`) are adjacent, so one 8-byte (4-byte) load gives both ends.
//! - **Value prefetch.** On a tag match, before the key compare, the value's
//!   first and last lines are prefetched: in the run, through the group's
//!   run pages (resident contiguously in a [`ViewSrc`]), or in the value
//!   heap. Only the column the entry's kind uses is prefetched.
//! - **Lent scan values.** [`scan_lent`] returns each value as a [`VRef`]
//!   into a resident page when it lies inside one page, and copies only
//!   values that cross a page boundary. Whole-group fetch no longer copies
//!   runs out first. [`scan`] is `scan_lent` plus a copy, for the tests.

use std::cmp::Ordering;
use std::ops::Range;

use gluon_simd::{Kernels, prefetch_read};
use gluon_storage::key::{MAX_SEQ, key_hash, tag};
use gluon_storage::{Error, Result};

use super::layout::{
    FLAG_CONT_NEXT, FLAG_CONT_PREV, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS,
    FLAGS_KNOWN, G_KEND, G_KINDS, G_TAGS, GROUP_SIZE, GROUPS_OFF, H_CP_LEN, H_FLAGS, H_KHEAP_LEN,
    H_KHEAP_OFF, H_KIND, H_LAYOUT, H_N, H_REND_OFF, H_RHASH_OFF, H_RUN_PAGES, H_SEQ_BASE,
    H_SEQ_MAX, H_SEQ_OFF, H_SEQ_W, H_VEND_OFF, H_VHEAP_LEN, H_VHEAP_OFF, HINTS_OFF, KIND_KEY_PAGE,
    LARGE_REF_LEN, LAYOUT_GB2, MAX_ENTRIES, MAX_KEY_LEN, SAME_KEY, Sections, rd16, rd32, rd64,
    seq_width,
};
use super::{
    DIR_ENTRIES, GroupTable, LARGE_VALUE_MAX, MAX_RUN_PAGES, PAGE_SIZE, Page, RUN_VALUE_MAX,
    SEGMENT_SIZE, Seq, ValueKind,
};
use crate::page::layout::{cmp_bytes, head, line64};
use crate::page::{FenceIndex, Separators};

fn corrupt(msg: &str) -> Error {
    Error::Corruption(format!("GB2 key page (P4 fast path): {msg}"))
}

/// The 16-byte line at `at` (`at + 16 <= PAGE_SIZE`; callers pass group
/// offsets below `0x880`).
#[inline]
fn line16(b: &[u8; PAGE_SIZE], at: usize) -> &[u8; 16] {
    let (line, _) = b[at..]
        .split_first_chunk::<16>()
        .expect("callers pass at + 16 <= PAGE_SIZE");
    line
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
    head: i32,
    valid: usize,
    suffix: &'k [u8],
}

/// Where the in-page search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Entry `i` is the newest visible version.
    Found(usize),
    /// The key's versions reach the end of the page, all above the
    /// snapshot, and continue on the next key page (`CONT_NEXT`).
    Continue,
    /// No visible version of the key starts on or continues from this page.
    Miss,
}

/// Where an entry's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loc {
    /// A tombstone.
    Empty,
    /// Bytes `start..end` of the key page (inside its value heap).
    Inline(usize, usize),
    /// Bytes `start..end` of the group's run.
    Run(u32, u32),
    /// A large extent: `first_page` of the large region, `len` bytes.
    Large { first_page: u32, len: u32 },
}

/// The decoded header of one `GB2` key page: every field the search reads,
/// checked once by [`PageHead::decode`]. Offsets are below 4,096, so they
/// fit a `u16`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageHead {
    seq_base: u64,
    seq_max: u64,
    n: u16,
    cp: u16,
    flags: u16,
    seq_off: u16,
    vend_off: u16,
    rend_off: u16,
    rhash_off: u16,
    kheap_off: u16,
    kheap_len: u16,
    vheap_off: u16,
    vheap_len: u16,
    seq_w: u8,
    run_pages: u8,
}

/// A resident key page's decoded view: its header and a copy of its hint
/// line. One 128-byte line, kept beside the frame (P4b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(128))]
pub struct PageView {
    hints: [u8; 64],
    head: PageHead,
}

impl Default for PageView {
    fn default() -> Self {
        PageView {
            hints: [0; 64],
            head: PageHead::default(),
        }
    }
}

impl PageView {
    /// Decodes and checks key page `b` (see [`PageHead::decode`]).
    pub fn decode(b: &[u8; PAGE_SIZE]) -> Result<PageView> {
        Ok(PageView {
            hints: *line64(b, HINTS_OFF),
            head: PageHead::decode(b)?,
        })
    }

    pub fn head(&self) -> &PageHead {
        &self.head
    }
}

impl PageHead {
    /// Entries on the page.
    pub fn len(&self) -> usize {
        usize::from(self.n)
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The page's `run_pages`.
    pub fn run_pages(&self) -> usize {
        usize::from(self.run_pages)
    }

    /// `rhash[j]` of page `b` (the page this head was decoded from), the
    /// expected XXH3 of run page `j` (`j < run_pages`).
    pub fn rhash(&self, b: &[u8; PAGE_SIZE], j: usize) -> Option<u64> {
        (j < self.run_pages()).then(|| rd64(b, usize::from(self.rhash_off) + 8 * j))
    }

    /// Constant-time header checks (design 04 §1.8 as far as the search
    /// relies on them): layout and kind bytes, known flags, `1 <= n <= 256`,
    /// `seq_w` the smallest width for the seq range, `seq_max <= MAX_SEQ`,
    /// `cp_len <= kheap_len`, `run_pages <= 64` and agreeing with
    /// `HAS_RUN`, and every section offset equal to the derived one, inside
    /// the payload.
    #[inline(never)]
    pub fn decode(b: &[u8; PAGE_SIZE]) -> Result<PageHead> {
        if b[H_LAYOUT] != LAYOUT_GB2 || b[H_KIND] != KIND_KEY_PAGE {
            return Err(corrupt("not a GB2 key page"));
        }
        let flags = rd16(b, H_FLAGS);
        if flags & !FLAGS_KNOWN != 0 {
            return Err(corrupt("unknown flags"));
        }
        let n = usize::from(rd16(b, H_N));
        if !(1..=MAX_ENTRIES).contains(&n) {
            return Err(corrupt("entry count out of range"));
        }
        let cp = usize::from(rd16(b, H_CP_LEN));
        let seq_w = usize::from(b[H_SEQ_W]);
        let seq_base = rd64(b, H_SEQ_BASE);
        let seq_max = rd64(b, H_SEQ_MAX);
        if seq_base > seq_max || seq_max > MAX_SEQ || seq_width(seq_max - seq_base) != seq_w {
            return Err(corrupt("seq range does not match seq width"));
        }
        let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
        let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
        let run_pages = usize::from(rd16(b, H_RUN_PAGES));
        let has_run = flags & FLAG_HAS_RUN != 0;
        if run_pages > MAX_RUN_PAGES || has_run != (run_pages >= 1) {
            return Err(corrupt("run_pages above 64 or disagreeing with HAS_RUN"));
        }
        if cp > kheap_len || cp > MAX_KEY_LEN {
            return Err(corrupt("common prefix longer than the key heap"));
        }
        let s = Sections::derive(n, seq_w, has_run, kheap_len, vheap_len, run_pages);
        if !s.fits()
            || usize::from(rd16(b, H_SEQ_OFF)) != s.seq_off
            || usize::from(rd16(b, H_VEND_OFF)) != s.vend_off
            || usize::from(rd16(b, H_KHEAP_OFF)) != s.kheap_off
            || usize::from(rd16(b, H_VHEAP_OFF)) != s.vheap_off
            || usize::from(rd16(b, H_REND_OFF)) != s.rend_off
            || usize::from(rd16(b, H_RHASH_OFF)) != s.rhash_off
        {
            return Err(corrupt("section offsets do not match the layout"));
        }
        // Every value below is bounded above (offsets < 4,096, n <= 256,
        // run_pages <= 64, seq_w <= 8), so the narrowing casts are exact.
        Ok(PageHead {
            seq_base,
            seq_max,
            n: n as u16,
            cp: cp as u16,
            flags,
            seq_off: s.seq_off as u16,
            vend_off: s.vend_off as u16,
            rend_off: s.rend_off as u16,
            rhash_off: s.rhash_off as u16,
            kheap_off: s.kheap_off as u16,
            kheap_len: kheap_len as u16,
            vheap_off: s.vheap_off as u16,
            vheap_len: vheap_len as u16,
            seq_w: seq_w as u8,
            run_pages: run_pages as u8,
        })
    }
}

/// A bounds-checked view of one `GB2` key page, built from its checked
/// [`PageHead`]: the page's bytes, its hint line (in the page, or in a
/// [`PageView`]) and, when the source holds them contiguously, its run
/// pages.
#[derive(Debug, Clone, Copy)]
pub struct KeyView<'a> {
    b: &'a [u8; PAGE_SIZE],
    hints: &'a [u8; 64],
    /// The group's run pages when resident back to back (a [`ViewSrc`]),
    /// else empty: the precomputed value page address of the group.
    run: &'a [Page],
    n: usize,
    g: usize,
    cp: usize,
    flags: u16,
    seq_w: usize,
    seq_off: usize,
    vend_off: usize,
    rend_off: usize,
    rhash_off: usize,
    kheap_off: usize,
    kheap_len: usize,
    vheap_off: usize,
    vheap_len: usize,
    run_pages: usize,
    /// `run_pages × 4,096`.
    run_bytes: usize,
    seq_base: Seq,
    seq_max: Seq,
}

impl<'a> KeyView<'a> {
    /// Decodes the header of `b` and views it (P4's parse-per-access path;
    /// see [`PageHead::decode`]).
    #[inline(never)]
    pub fn parse(b: &'a [u8; PAGE_SIZE]) -> Result<Self> {
        let h = PageHead::decode(b)?;
        Ok(Self::from_head(b, line64(b, HINTS_OFF), &h, &[]))
    }

    /// The view of page `b` through its decoded view `v` (decoded from
    /// `b`'s bytes when they were admitted), with its run pages `run` when
    /// they are resident back to back (else empty).
    #[inline]
    pub fn of(b: &'a [u8; PAGE_SIZE], v: &'a PageView, run: &'a [Page]) -> Self {
        Self::from_head(b, &v.hints, &v.head, run)
    }

    #[inline(always)]
    fn from_head(
        b: &'a [u8; PAGE_SIZE],
        hints: &'a [u8; 64],
        h: &PageHead,
        run: &'a [Page],
    ) -> Self {
        let n = usize::from(h.n);
        let run_pages = usize::from(h.run_pages);
        KeyView {
            b,
            hints,
            run: if run.len() == run_pages { run } else { &[] },
            n,
            g: n.div_ceil(16),
            cp: usize::from(h.cp),
            flags: h.flags,
            seq_w: usize::from(h.seq_w),
            seq_off: usize::from(h.seq_off),
            vend_off: usize::from(h.vend_off),
            rend_off: usize::from(h.rend_off),
            rhash_off: usize::from(h.rhash_off),
            kheap_off: usize::from(h.kheap_off),
            kheap_len: usize::from(h.kheap_len),
            vheap_off: usize::from(h.vheap_off),
            vheap_len: usize::from(h.vheap_len),
            run_pages,
            run_bytes: run_pages * PAGE_SIZE,
            seq_base: h.seq_base,
            seq_max: h.seq_max,
        }
    }

    /// The group's run pages when the source holds them back to back.
    pub fn run(&self) -> &'a [Page] {
        self.run
    }

    /// Entries on the page.
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The page's `run_pages`.
    pub fn run_pages(&self) -> usize {
        self.run_pages
    }

    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// The page's bytes.
    pub fn bytes(&self) -> &'a [u8; PAGE_SIZE] {
        self.b
    }

    /// `rhash[j]`, the expected XXH3 of run page `j` (`j < run_pages`).
    pub fn rhash(&self, j: usize) -> Option<u64> {
        (j < self.run_pages).then(|| rd64(self.b, self.rhash_off + 8 * j))
    }

    /// The run's length, `rend[n-1]` (0 without a run). Checked against
    /// `run_pages`.
    pub fn run_len(&self) -> Result<u32> {
        if self.rend_off == 0 {
            return Ok(0);
        }
        let r = self.rend(self.n - 1);
        if r as usize > self.run_bytes {
            return Err(corrupt("rend passes the run"));
        }
        Ok(r)
    }

    // Column access. `parse` checked that every section lies inside the
    // payload at its derived offset, so for `grp < g` and `i < n` the
    // indices below are in bounds.

    #[inline]
    fn group_off(grp: usize) -> usize {
        GROUPS_OFF + grp * GROUP_SIZE
    }

    #[inline]
    fn hints(&self) -> &'a [u8; 64] {
        self.hints
    }

    #[inline]
    fn heads(&self, grp: usize) -> &'a [u8; 64] {
        line64(self.b, Self::group_off(grp))
    }

    #[inline]
    fn tags(&self, grp: usize) -> &'a [u8; 16] {
        line16(self.b, Self::group_off(grp) + G_TAGS)
    }

    #[inline]
    fn kinds(&self, grp: usize) -> &'a [u8; 16] {
        line16(self.b, Self::group_off(grp) + G_KINDS)
    }

    #[inline]
    fn kend_at(i: usize) -> usize {
        Self::group_off(i / 16) + G_KEND + 2 * (i % 16)
    }

    #[inline]
    fn kend(&self, i: usize) -> usize {
        usize::from(rd16(self.b, Self::kend_at(i)))
    }

    #[inline]
    fn kind_byte(&self, i: usize) -> u8 {
        self.b[Self::group_off(i / 16) + G_KINDS + i % 16]
    }

    /// `rend[i]`; only on a page with a run (`rend_off != 0`).
    #[inline]
    fn rend(&self, i: usize) -> u32 {
        rd32(self.b, self.rend_off + 4 * i)
    }

    /// `(vend[i-1], vend[i])` (`vend[-1]` = 0): one 4-byte load, the two
    /// slots being adjacent.
    #[inline(always)]
    fn vend_pair(&self, i: usize) -> (usize, usize) {
        if i == 0 {
            return (0, usize::from(rd16(self.b, self.vend_off)));
        }
        let x = rd32(self.b, self.vend_off + 2 * (i - 1));
        ((x & 0xFFFF) as usize, (x >> 16) as usize)
    }

    /// `(rend[i-1], rend[i])` (`rend[-1]` = 0): one 8-byte load. Only on a
    /// page with a run (`rend_off != 0`).
    #[inline(always)]
    fn rend_pair(&self, i: usize) -> (u32, u32) {
        if i == 0 {
            return (0, self.rend(0));
        }
        let x = rd64(self.b, self.rend_off + 4 * (i - 1));
        (x as u32, (x >> 32) as u32)
    }

    #[inline]
    fn kheap(&self) -> &'a [u8] {
        let b: &'a [u8; PAGE_SIZE] = self.b;
        &b[self.kheap_off..self.kheap_off + self.kheap_len]
    }

    #[inline]
    fn prefix(&self) -> &'a [u8] {
        &self.kheap()[..self.cp]
    }

    /// Stored head of entry `i`, as the `i32` lane value.
    #[inline]
    fn head_of(&self, i: usize) -> i32 {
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

    /// Sequence number of entry `i`.
    #[inline]
    pub fn seq(&self, i: usize) -> Result<Seq> {
        let delta = self.seq_delta(i);
        if delta > self.seq_max - self.seq_base {
            return Err(corrupt("seq delta above seq_max"));
        }
        Ok(self.seq_base + delta)
    }

    #[inline]
    fn seq_delta(&self, i: usize) -> u64 {
        let w = self.seq_w;
        let at = self.seq_off + i * w;
        let b = self.b;
        // Fixed-size reads per width, so no variable-length copy.
        match w {
            0 => 0,
            1 => u64::from(b[at]),
            2 => u64::from(rd16(b, at)),
            4 => u64::from(rd32(b, at)),
            _ => rd64(b, at),
        }
    }

    /// The value class of entry `i`.
    #[inline]
    pub fn kind(&self, i: usize) -> Result<ValueKind> {
        kind_of(self.kind_byte(i))
    }

    /// Entry `i`'s full user key, appended to `out`.
    #[inline]
    pub fn write_key(&self, i: usize, out: &mut Vec<u8>) -> Result<()> {
        let valid = self.valid(i)?;
        let suffix = self.suffix(i)?;
        let hb = (self.head_of(i) as u32 ^ 0x8000_0000).to_be_bytes();
        out.extend_from_slice(self.prefix());
        out.extend_from_slice(&hb[..valid]);
        out.extend_from_slice(suffix);
        Ok(())
    }

    /// Where entry `i`'s value is, every bound checked: an inline value
    /// inside the value heap; a run value inside the run and at most
    /// 65,536 bytes; a large reference of 16 bytes with a length in
    /// 65,537..=67,108,864.
    #[inline]
    pub fn loc(&self, i: usize) -> Result<Loc> {
        match self.kind(i)? {
            ValueKind::Tombstone => Ok(Loc::Empty),
            ValueKind::Inline => {
                let (s, e) = self.vslot(i)?;
                Ok(Loc::Inline(self.vheap_off + s, self.vheap_off + e))
            }
            ValueKind::Run => {
                if self.rend_off == 0 {
                    return Err(corrupt("a run value on a page without a run"));
                }
                let (s, e) = self.rend_pair(i);
                if s > e || e as usize > self.run_bytes || (e - s) as usize > RUN_VALUE_MAX {
                    return Err(corrupt("rend out of order or past the run"));
                }
                Ok(Loc::Run(s, e))
            }
            ValueKind::Large => {
                let (s, e) = self.vslot(i)?;
                if e - s != LARGE_REF_LEN {
                    return Err(corrupt("a large slot that is not 16 bytes"));
                }
                let at = self.vheap_off + s;
                let first_page = rd32(self.b, at);
                let len = rd32(self.b, at + 4);
                if (len as usize) <= RUN_VALUE_MAX || len as usize > LARGE_VALUE_MAX {
                    return Err(corrupt("large len outside 65,537..=67,108,864"));
                }
                Ok(Loc::Large { first_page, len })
            }
        }
    }

    /// Entry `i`'s slot in the value heap, relative to `vheap_off`.
    #[inline]
    fn vslot(&self, i: usize) -> Result<(usize, usize)> {
        let (s, e) = self.vend_pair(i);
        if s > e || e > self.vheap_len {
            return Err(corrupt("value ends out of order or past the value heap"));
        }
        Ok((s, e))
    }

    /// Splits `key` against the page prefix. `Err(Less)` when `key` sorts
    /// before every entry of the page, `Err(Greater)` when after.
    #[inline]
    fn needle<'k>(&self, key: &'k [u8], k: &Kernels) -> std::result::Result<Needle<'k>, Ordering> {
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

    /// Prefetches the lines a hit on entry `i` reads next, before its key
    /// compare, so that their misses overlap with it: the key heap at its
    /// suffix, its seq and, by its kind, the first and last line of its
    /// value. The value's ends come from one load of the `rend` (`vend`)
    /// pair; a run value is prefetched only when the run is resident back to
    /// back (`self.run`). Nothing here is trusted: a prefetch never faults,
    /// and `loc` checks the ends before any read.
    #[inline(always)]
    fn prefetch_entry(&self, i: usize) {
        let b = self.b.as_ptr();
        let start = if i == 0 { self.cp } else { self.kend(i - 1) };
        prefetch_read(b.wrapping_add(self.kheap_off + start));
        if self.seq_w > 0 {
            prefetch_read(b.wrapping_add(self.seq_off + i * self.seq_w));
        }
        match self.kind_byte(i) & 0x07 {
            4 if self.rend_off != 0 && !self.run.is_empty() => {
                let (s, e) = self.rend_pair(i);
                prefetch_run(self.run, s as usize);
                if e > s {
                    prefetch_run(self.run, e as usize - 1);
                }
            }
            4 if self.rend_off != 0 => {
                prefetch_read(b.wrapping_add(self.rend_off + 4 * i));
            }
            // Inline: the `vend` line only. Loading the pair to prefetch the
            // value too cost an inline get about 25 ns at 100 B (P4b): the
            // value is on the page already being read.
            _ => prefetch_read(b.wrapping_add(self.vend_off + 2 * i)),
        }
    }

    /// Index of the first entry whose user key equals the needle. Ranks the
    /// needle's head over the hints and then one group's heads
    /// (`rank16_i32`), filters the tie run with the tags (`match16_u8`) and
    /// verifies the key bytes (head, then `mismatch` on the suffix). The run
    /// is followed into later groups while it fills a group to its end.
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
                    self.prefetch_entry(i);
                    // Heads are equal inside `start..end` by the rank.
                    if self.cmp_tied(i, nd, k)? == Ordering::Equal {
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

    /// Walks the key's versions from entry `i` (whose key is the needle) to
    /// the newest one with `seq <= snapshot`.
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

    /// The in-page search on the key page where a get starts.
    #[inline(never)]
    pub(crate) fn search(&self, key: &[u8], t: u8, snapshot: Seq, k: &Kernels) -> Result<Step> {
        let Ok(nd) = self.needle(key, k) else {
            return Ok(Step::Miss);
        };
        match self.find_key(&nd, t, k)? {
            None => Ok(Step::Miss),
            Some(i) => self.walk(i, snapshot),
        }
    }

    /// The search on a key page the key's versions continue onto: entry 0
    /// holds the key (`CONT_PREV`), so no key bytes are compared.
    #[inline]
    pub(crate) fn search_continued(&self, snapshot: Seq) -> Result<Step> {
        if self.flags & FLAG_CONT_PREV == 0 || self.kind_byte(0) & SAME_KEY == 0 {
            return Err(corrupt(
                "CONT_NEXT key page followed by one without CONT_PREV",
            ));
        }
        self.walk(0, snapshot)
    }

    /// Index of the first entry whose user key is `>= key` (`n` when
    /// none): `rank16_i32` over the hints, then over one group's heads,
    /// then the entries whose head ties the needle's, compared in order.
    #[inline(never)]
    pub fn lower_bound(&self, key: &[u8], k: &Kernels) -> Result<usize> {
        let nd = match self.needle(key, k) {
            Ok(nd) => nd,
            Err(Ordering::Greater) => return Ok(self.n),
            Err(_) => return Ok(0),
        };
        let (lt, _) = k.rank16_i32(self.hints(), nd.head);
        let grp = lt as usize;
        if grp >= self.g {
            return Ok(self.n);
        }
        let (lt, _) = k.rank16_i32(self.heads(grp), nd.head);
        let mut i = (16 * grp + lt as usize).min(self.n);
        while i < self.n
            && self.head_of(i) == nd.head
            && self.cmp_tied(i, &nd, k)? == Ordering::Less
        {
            i += 1;
        }
        Ok(i)
    }
}

/// Prefetches byte `off` of a run held in `run` (skipped when `off` is past
/// it: the entry is corrupt and `loc` will say so).
#[inline(always)]
fn prefetch_run(run: &[Page], off: usize) {
    if let Some(pg) = run.get(off / PAGE_SIZE) {
        prefetch_read(pg.bytes().as_ptr().wrapping_add(off % PAGE_SIZE));
    }
}

/// The value class of a `kinds` byte.
#[inline]
fn kind_of(kb: u8) -> Result<ValueKind> {
    match kb & 0x07 {
        0 => Ok(ValueKind::Inline),
        1 => Ok(ValueKind::Tombstone),
        3 => Ok(ValueKind::Large),
        4 => Ok(ValueKind::Run),
        _ => Err(corrupt("unknown kind code")),
    }
}

// ───────────────────────────── index ─────────────────────────────

/// What the reader keeps in memory per table: the fence over the key
/// pages' first keys (P1's [`FenceIndex`], with a copy of the first keys to
/// settle head ties) and, per key page, its logical page, `run_pages`,
/// entry count and front region. Design 04 §2.2's fence leaf carries the
/// page, run and front; the entry count is a lab addition for the scan
/// planner (2 bytes per key page).
#[derive(Debug)]
pub struct FastIndex {
    fence: FenceIndex,
    seps: Separators,
    pages: Vec<u32>,
    runs: Vec<u8>,
    counts: Vec<u16>,
    group_pages: u32,
    total_pages: u32,
}

impl FastIndex {
    /// Builds the index of `t` from its key pages, and checks that the key
    /// pages tile the group region (`page + 1 + run_pages` is the next key
    /// page, the last one's run ends at `group_pages`) and agree with the
    /// table's fence entries.
    pub fn build(t: &GroupTable) -> Result<FastIndex> {
        let g = t.fence.len();
        let mut firsts = Vec::with_capacity(g);
        let mut cont = Vec::with_capacity(g);
        let mut pages = Vec::with_capacity(g);
        let mut runs = Vec::with_capacity(g);
        let mut counts = Vec::with_capacity(g);
        let mut next = 0u64;
        for r in &t.fence {
            if u64::from(r.page) != next {
                return Err(corrupt("key pages do not tile the group region"));
            }
            let page = t
                .pages
                .get(r.page as usize)
                .ok_or_else(|| corrupt("fence names a page past the table"))?;
            let v = KeyView::parse(page.bytes())?;
            if v.run_pages != usize::from(r.run) {
                return Err(corrupt("run_pages disagrees with the fence"));
            }
            let mut k0 = Vec::new();
            v.write_key(0, &mut k0)?;
            firsts.push(k0);
            cont.push(v.flags & FLAG_CONT_PREV != 0);
            pages.push(r.page);
            runs.push(r.run);
            counts.push(v.n as u16);
            next = u64::from(r.page) + 1 + u64::from(r.run);
        }
        if next != u64::from(t.meta.group_pages) {
            return Err(corrupt("the last group does not end at group_pages"));
        }
        let total_pages =
            u32::try_from(t.pages.len()).map_err(|_| corrupt("table of 2^32 pages or more"))?;
        Ok(FastIndex {
            fence: FenceIndex::from_first_keys(&firsts, &cont),
            seps: Separators::from_keys(&firsts),
            pages,
            runs,
            counts,
            group_pages: t.meta.group_pages,
            total_pages,
        })
    }

    /// Number of key pages.
    pub fn key_pages(&self) -> usize {
        self.pages.len()
    }

    /// Logical page of key page `ord`.
    pub fn page(&self, ord: usize) -> Option<u32> {
        self.pages.get(ord).copied()
    }

    /// `run_pages` of key page `ord`.
    pub fn run(&self, ord: usize) -> u32 {
        self.runs.get(ord).map_or(0, |&r| u32::from(r))
    }

    /// Entries on key page `ord`.
    pub fn count(&self, ord: usize) -> usize {
        self.counts.get(ord).map_or(0, |&c| usize::from(c))
    }

    pub fn group_pages(&self) -> u32 {
        self.group_pages
    }

    /// Pages of the table: group region plus large region.
    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    /// Whether logical page `p` is a key page.
    pub fn is_key_page(&self, p: u32) -> bool {
        self.pages.binary_search(&p).is_ok()
    }

    /// The key page that owns logical page `p` of the group region: the
    /// last key page at or before it.
    pub fn owner(&self, p: u32) -> Option<usize> {
        if p >= self.group_pages {
            return None;
        }
        self.pages.partition_point(|&q| q <= p).checked_sub(1)
    }

    /// Bytes of memory the index holds.
    pub fn memory_bytes(&self) -> usize {
        self.fence.index_bytes()
            + self.seps.bytes()
            + 4 * self.pages.len()
            + self.runs.len()
            + 2 * self.counts.len()
    }

    /// The fence search: the key page where a get of `key` starts (the page
    /// holding its first entry, or where it would be). `key_pages() > 0`.
    #[inline(never)]
    pub fn locate(&self, key: &[u8], k: &Kernels) -> usize {
        self.fence.search_by(&self.seps, key, k, &mut 0)
    }
}

// ───────────────────────────── page sources ─────────────────────────────

/// Where pages come from. `want_*` make pages resident (a file source
/// reads them; the memory source does nothing); [`Src::page`] then returns
/// them. A page used by an operation stays resident until the next
/// [`Src::begin`].
pub trait Src {
    /// Starts one operation (a get or a scan).
    fn begin(&mut self) {}
    /// Key page `ord`; with `whole`, its run pages too.
    fn want_key(&mut self, idx: &FastIndex, ord: usize, whole: bool) -> Result<()>;
    /// Key pages `ords`, read together where a source can; with `whole`,
    /// their runs too.
    fn want_keys(&mut self, idx: &FastIndex, ords: Range<usize>, whole: bool) -> Result<()>;
    /// The run pages holding bytes `start..end` of the run of the key page
    /// at logical page `key_page`, for each span. Spans are in page order.
    /// With `rule` (a scan), a source that reads applies design 04 §3.4's
    /// whole-run rule per group.
    fn want_values(&mut self, idx: &FastIndex, spans: &[(u32, u32, u32)], rule: bool)
    -> Result<()>;
    /// Pages `first..first + count` of the table (a large extent).
    fn want_pages(&mut self, idx: &FastIndex, first: u32, count: u32) -> Result<()>;
    /// Logical page `p`, which a `want_*` of this operation made resident.
    fn page(&self, p: u32) -> Result<&[u8; PAGE_SIZE]>;
    /// Key page `ord`'s view; a `want_key*` of this operation made it
    /// resident. The default decodes the header on every call (P4's path,
    /// kept by [`MemSrc`]); [`ViewSrc`] and `FileSrc` return the view
    /// decoded when the page became resident.
    #[inline]
    fn view(&self, idx: &FastIndex, ord: usize) -> Result<KeyView<'_>> {
        let p = idx
            .page(ord)
            .ok_or_else(|| corrupt("key page ordinal past the index"))?;
        let v = KeyView::parse(self.page(p)?)?;
        if v.run_pages as u32 != idx.run(ord) || v.n != idx.count(ord) {
            return Err(corrupt("key page disagrees with the index"));
        }
        Ok(v)
    }
}

/// Pages held in memory: the frames of a fully cached table.
#[derive(Debug, Clone, Copy)]
pub struct MemSrc<'a> {
    pub pages: &'a [Page],
}

impl Src for MemSrc<'_> {
    #[inline(always)]
    fn want_key(&mut self, _: &FastIndex, _: usize, _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_keys(&mut self, _: &FastIndex, _: Range<usize>, _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_values(&mut self, _: &FastIndex, _: &[(u32, u32, u32)], _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_pages(&mut self, _: &FastIndex, _: u32, _: u32) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn page(&self, p: u32) -> Result<&[u8; PAGE_SIZE]> {
        self.pages
            .get(p as usize)
            .map(Page::bytes)
            .ok_or_else(|| corrupt("page past the table"))
    }
}

/// A fully cached table with each key page's [`PageView`] decoded once, at
/// construction (the cached frames' admission). The P4b cached path: a
/// lookup reads the view line, never the page's header line, and gets the
/// group's run pages as one slice.
#[derive(Debug)]
pub struct ViewSrc<'a> {
    pages: &'a [Page],
    views: Vec<PageView>,
}

impl<'a> ViewSrc<'a> {
    /// Decodes every key page of `pages` that `idx` names, checking each
    /// against the index (run pages, entry count) and that its run lies
    /// inside `pages`.
    pub fn new(pages: &'a [Page], idx: &FastIndex) -> Result<ViewSrc<'a>> {
        let mut views = Vec::with_capacity(idx.key_pages());
        for ord in 0..idx.key_pages() {
            let p = idx.page(ord).unwrap_or(u32::MAX) as usize;
            let page = pages
                .get(p)
                .ok_or_else(|| corrupt("key page past the table"))?;
            let v = PageView::decode(page.bytes())?;
            let run = v.head.run_pages();
            if run as u32 != idx.run(ord) || v.head.len() != idx.count(ord) {
                return Err(corrupt("key page disagrees with the index"));
            }
            if p + 1 + run > pages.len() {
                return Err(corrupt("run passes the table"));
            }
            views.push(v);
        }
        Ok(ViewSrc { pages, views })
    }

    /// Bytes the decoded views hold.
    pub fn memory_bytes(&self) -> usize {
        self.views.len() * std::mem::size_of::<PageView>()
    }
}

impl Src for ViewSrc<'_> {
    #[inline(always)]
    fn want_key(&mut self, _: &FastIndex, _: usize, _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_keys(&mut self, _: &FastIndex, _: Range<usize>, _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_values(&mut self, _: &FastIndex, _: &[(u32, u32, u32)], _: bool) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn want_pages(&mut self, _: &FastIndex, _: u32, _: u32) -> Result<()> {
        Ok(())
    }
    #[inline(always)]
    fn page(&self, p: u32) -> Result<&[u8; PAGE_SIZE]> {
        self.pages
            .get(p as usize)
            .map(Page::bytes)
            .ok_or_else(|| corrupt("page past the table"))
    }
    #[inline(always)]
    fn view(&self, idx: &FastIndex, ord: usize) -> Result<KeyView<'_>> {
        let (Some(v), Some(p)) = (self.views.get(ord), idx.page(ord)) else {
            return Err(corrupt("key page ordinal past the views"));
        };
        let p = p as usize;
        let b = self
            .pages
            .get(p)
            .ok_or_else(|| corrupt("key page past the table"))?;
        let run = self
            .pages
            .get(p + 1..p + 1 + v.head.run_pages())
            .unwrap_or(&[]);
        Ok(KeyView::of(b.bytes(), v, run))
    }
}

// ───────────────────────────── point get ─────────────────────────────

/// A get's answer: the newest visible version's seq and class. The value
/// is in the caller's buffer (empty for a tombstone).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub seq: Seq,
    pub kind: ValueKind,
}

/// The newest version of `key` with `seq <= snapshot` (tombstones
/// included), its value copied into `out`. See the module notes.
#[inline]
pub fn get<S: Src>(
    src: &mut S,
    idx: &FastIndex,
    key: &[u8],
    snapshot: Seq,
    k: &Kernels,
    out: &mut Vec<u8>,
) -> Result<Option<Hit>> {
    out.clear();
    src.begin();
    if idx.pages.is_empty() {
        return Ok(None);
    }
    let t = tag(key_hash(key));
    let mut ord = idx.locate(key, k);
    let mut continued = false;
    loop {
        let p = idx
            .page(ord)
            .ok_or_else(|| corrupt("fence position past the key pages"))?;
        src.want_key(idx, ord, false)?;
        let view = src.view(idx, ord)?;
        let step = if continued {
            view.search_continued(snapshot)?
        } else {
            view.search(key, t, snapshot, k)?
        };
        match step {
            Step::Miss => return Ok(None),
            Step::Found(i) => {
                let hit = Hit {
                    seq: view.seq(i)?,
                    kind: view.kind(i)?,
                };
                match view.loc(i)? {
                    Loc::Empty => {}
                    Loc::Inline(s, e) => copy_inline(view.bytes(), s, e, out),
                    Loc::Run(s, e) if !view.run.is_empty() => {
                        // The run is resident back to back: no lookups.
                        copy_run_slice(view.run, s, e, out)?;
                    }
                    Loc::Run(s, e) => {
                        src.want_values(idx, &[(p, s, e)], false)?;
                        copy_run(src, p, s, e, out)?;
                    }
                    Loc::Large { first_page, len } => {
                        let (first, count) = large_extent(idx, first_page, len)?;
                        src.want_pages(idx, first, count)?;
                        copy_pages(src, first, len as usize, out)?;
                    }
                }
                return Ok(Some(hit));
            }
            Step::Continue => {
                let next = u64::from(p) + 1 + view.run_pages as u64;
                ord += 1;
                match idx.page(ord) {
                    Some(np) if u64::from(np) == next => {}
                    _ => return Err(corrupt("CONT_NEXT on the last key page")),
                }
                continued = true;
            }
        }
    }
}

/// Copies bytes `s..e` of a key page (a checked inline slot).
#[inline(never)]
fn copy_inline(b: &[u8; PAGE_SIZE], s: usize, e: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&b[s..e]);
}

/// Copies bytes `s..e` of the run of the key page at `p`, piece by piece
/// from its run pages. `loc` checked `e <= run_pages × 4,096`, and the
/// index that the run lies inside the group region.
#[inline(never)]
fn copy_run<S: Src>(src: &S, p: u32, s: u32, e: u32, out: &mut Vec<u8>) -> Result<()> {
    let (mut off, end) = (s as usize, e as usize);
    while off < end {
        let q = p as usize + 1 + off / PAGE_SIZE;
        let at = off % PAGE_SIZE;
        let take = (PAGE_SIZE - at).min(end - off);
        let page = src.page(q as u32)?;
        out.extend_from_slice(&page[at..at + take]);
        off += take;
    }
    Ok(())
}

/// Copies bytes `s..e` of a run held as the page slice `run` (`loc`
/// checked `e <= run.len() × 4,096`; checked again here).
#[inline(never)]
fn copy_run_slice(run: &[Page], s: u32, e: u32, out: &mut Vec<u8>) -> Result<()> {
    let (mut off, end) = (s as usize, e as usize);
    while off < end {
        let at = off % PAGE_SIZE;
        let take = (PAGE_SIZE - at).min(end - off);
        let page = run
            .get(off / PAGE_SIZE)
            .ok_or_else(|| corrupt("value past the run"))?;
        out.extend_from_slice(&page.bytes()[at..at + take]);
        off += take;
    }
    Ok(())
}

/// The data pages of a large extent: its first page (after the directory
/// pages) and count, checked against the table.
fn large_extent(idx: &FastIndex, first_page: u32, len: u32) -> Result<(u32, u32)> {
    let segments = u64::from(len).div_ceil(SEGMENT_SIZE as u64);
    let dir = segments.div_ceil(DIR_ENTRIES as u64);
    let data = u64::from(len).div_ceil(PAGE_SIZE as u64);
    let first = u64::from(idx.group_pages) + u64::from(first_page) + dir;
    if first + data > u64::from(idx.total_pages) {
        return Err(corrupt("large extent passes the table"));
    }
    Ok((first as u32, data as u32))
}

/// Copies the first `len` bytes of the pages from `first` on (a large
/// extent's segments are whole pages back to back, so its bytes are
/// contiguous). The directory is not re-verified: frames are verified.
fn copy_pages<S: Src>(src: &S, first: u32, len: usize, out: &mut Vec<u8>) -> Result<()> {
    let mut off = 0usize;
    while off < len {
        let page = src.page(first + (off / PAGE_SIZE) as u32)?;
        let take = PAGE_SIZE.min(len - off);
        out.extend_from_slice(&page[..take]);
        off += take;
    }
    Ok(())
}

// ───────────────────────────── scan ─────────────────────────────

/// How a scan reads values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetch {
    /// Decide from the key pages, then fetch exactly the values returned
    /// (design 04 §3, "selective fetch").
    Selective,
    /// Read and copy every group the scan spans whole, then pick the
    /// values out of the copy.
    WholeGroup,
}

/// One scan's parameters.
#[derive(Debug, Clone, Copy)]
pub struct ScanSpec<'k> {
    /// First user key (inclusive).
    pub start: &'k [u8],
    pub snapshot: Seq,
    /// Visible entries to examine.
    pub limit: usize,
    /// Of the visible entries, return only those whose key passes.
    pub filter: Option<fn(&[u8]) -> bool>,
    pub fetch: Fetch,
    /// 16-lane visibility masks (`true`) or the entry-by-entry oracle.
    pub simd: bool,
}

/// Where a scan's value is: lent from a resident page, or copied into the
/// output's spill buffer (a value crossing a page boundary, or a large
/// value). Valid until the source's next operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VRef {
    /// Bytes `at..at + len` of logical page `p`.
    Page { p: u32, at: u16, len: u16 },
    /// Bytes `at..at + len` of [`ScanOut::spill`].
    Spill { at: u32, len: u32 },
}

/// A scan's result, column by column: keys back to back with their ends,
/// and per entry a [`VRef`] to its value ([`scan_lent`]). [`scan`] also
/// copies the values back to back into `vals`, with their ends in `vends`.
#[derive(Debug, Default, Clone)]
pub struct ScanOut {
    pub keys: Vec<u8>,
    pub kends: Vec<u32>,
    pub vals: Vec<u8>,
    pub vends: Vec<u32>,
    pub refs: Vec<VRef>,
    pub spill: Vec<u8>,
}

impl ScanOut {
    pub fn clear(&mut self) {
        self.keys.clear();
        self.kends.clear();
        self.vals.clear();
        self.vends.clear();
        self.refs.clear();
        self.spill.clear();
    }

    /// Entries returned.
    pub fn len(&self) -> usize {
        self.kends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kends.is_empty()
    }

    /// Key of entry `i`.
    pub fn key(&self, i: usize) -> Option<&[u8]> {
        let ks = if i == 0 {
            0
        } else {
            *self.kends.get(i - 1)? as usize
        };
        let ke = *self.kends.get(i)? as usize;
        self.keys.get(ks..ke)
    }

    /// Entry `i` as `(key, value)`, from the copied values ([`scan`]).
    pub fn entry(&self, i: usize) -> Option<(&[u8], &[u8])> {
        let vs = if i == 0 {
            0
        } else {
            *self.vends.get(i - 1)? as usize
        };
        let ve = *self.vends.get(i)? as usize;
        Some((self.key(i)?, self.vals.get(vs..ve)?))
    }

    /// Value of entry `i` from a [`scan_lent`], borrowed from `src` (the
    /// source the scan ran on, before its next operation) or the spill.
    #[inline]
    pub fn value<'a, S: Src + ?Sized>(&'a self, src: &'a S, i: usize) -> Result<&'a [u8]> {
        match self.refs.get(i) {
            Some(&VRef::Page { p, at, len }) => {
                let (at, len) = (usize::from(at), usize::from(len));
                src.page(p)?
                    .get(at..at + len)
                    .ok_or_else(|| corrupt("lent value past its page"))
            }
            Some(&VRef::Spill { at, len }) => self
                .spill
                .get(at as usize..at as usize + len as usize)
                .ok_or_else(|| corrupt("spilled value past the spill")),
            None => Err(corrupt("no such scan entry")),
        }
    }
}

/// What one scan touched.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScanStats {
    /// Visible entries examined.
    pub visible: u64,
    /// Entries returned (that passed the filter).
    pub returned: u64,
    /// Key pages visited.
    pub key_pages: u64,
    /// Run pages the scan asked for its values: the pages under the
    /// selected values (selective) or every run page of the spanned groups
    /// (whole). A reading source may widen a selective request by the
    /// whole-run rule; its `IoStats` count that.
    pub run_pages: u64,
    /// Values copied into the spill (crossing a page boundary, or large).
    pub spilled: u64,
}

/// One returned entry while a batch is decided: its key page and index,
/// and where its value is.
#[derive(Debug, Clone, Copy)]
struct Sel {
    ord: usize,
    loc: Loc,
}

/// Reusable scratch for [`scan`].
#[derive(Debug, Default)]
pub struct Scratch {
    sel: Vec<Sel>,
    spans: Vec<(u32, u32, u32)>,
}

/// Whether the current user key has been resolved: its newest visible
/// version was found (and returned or hidden by a tombstone).
#[derive(Debug, Default, Clone, Copy)]
struct VisState {
    done: bool,
}

/// Visible entries of a page in `from..n`, as a bit set over the entry
/// index, at most `max` of them; also returns how many.
type Mask = [u64; 4];

#[inline]
fn set_bit(m: &mut Mask, i: usize) {
    m[i / 64] |= 1 << (i % 64);
}

/// The visibility decision for entries `from..` of `v` (design 04 §3:
/// visible = the newest version with `seq <= snapshot` of its user key,
/// and not a tombstone).
///
/// A page whose `seq_max <= snapshot` with `UNIQUE_KEYS`, without
/// `CONT_PREV` and without `HAS_TOMBSTONE` is all visible from its flags
/// alone, on both paths. Otherwise `simd` builds per 16-lane group the
/// masks of `SAME_KEY`, tombstones and `seq <= snapshot` from the `kinds`
/// and seq columns, then resolves the key runs over the bits; the scalar
/// path decides entry by entry.
#[inline(never)]
fn visible(
    v: &KeyView<'_>,
    from: usize,
    max: usize,
    snapshot: Seq,
    st: &mut VisState,
    simd: bool,
) -> Result<(Mask, usize)> {
    let mut m: Mask = [0; 4];
    let n = v.n;
    if from >= n || max == 0 {
        return Ok((m, 0));
    }
    let f = v.flags;
    if v.seq_max <= snapshot
        && f & FLAG_UNIQUE_KEYS != 0
        && f & FLAG_CONT_PREV == 0
        && f & FLAG_HAS_TOMBSTONE == 0
    {
        let to = n.min(from + max);
        // Validate the kinds codes the emit step relies on.
        for i in from..to {
            kind_of(v.kind_byte(i))?;
            set_bit(&mut m, i);
        }
        st.done = true;
        return Ok((m, to - from));
    }
    if simd {
        visible_lanes(v, from, max, snapshot, st, &mut m)
    } else {
        visible_scalar(v, from, max, snapshot, st, &mut m)
    }
}

/// The entry-by-entry oracle of [`visible`].
fn visible_scalar(
    v: &KeyView<'_>,
    from: usize,
    max: usize,
    snapshot: Seq,
    st: &mut VisState,
    m: &mut Mask,
) -> Result<(Mask, usize)> {
    let mut count = 0;
    for i in from..v.n {
        let kb = v.kind_byte(i);
        let kind = kind_of(kb)?;
        if kb & SAME_KEY == 0 {
            st.done = false;
        }
        if st.done {
            continue;
        }
        if v.seq(i)? > snapshot {
            continue;
        }
        st.done = true;
        if kind == ValueKind::Tombstone {
            continue;
        }
        set_bit(m, i);
        count += 1;
        if count == max {
            break;
        }
    }
    Ok((*m, count))
}

/// The 16-lane version of [`visible`]: masks built over whole lines of the
/// `kinds` and seq columns (loops of fixed length that the compiler turns
/// into vector compares), then the key runs resolved over the bits.
fn visible_lanes(
    v: &KeyView<'_>,
    from: usize,
    max: usize,
    snapshot: Seq,
    st: &mut VisState,
    m: &mut Mask,
) -> Result<(Mask, usize)> {
    let n = v.n;
    let span = v.seq_max - v.seq_base;
    let mut count = 0;
    for grp in from / 16..v.g {
        let base = 16 * grp;
        let lanes = (n - base).min(16);
        let kinds = v.kinds(grp);
        let (mut same, mut tomb, mut bad) = (0u32, 0u32, 0u32);
        for (l, &kb) in kinds.iter().enumerate() {
            let c = kb & 0x07;
            same |= u32::from(kb >> 7) << l;
            tomb |= u32::from(c == 1) << l;
            bad |= u32::from(c == 2 || c > 4) << l;
        }
        let le = seq_le_mask(v, base, lanes, snapshot, span)?;
        let lo = from.saturating_sub(base);
        let live = lane_mask(lo.min(lanes), lanes);
        if bad & live != 0 {
            return Err(corrupt("unknown kind code"));
        }
        for l in lo..lanes {
            let bit = 1u32 << l;
            if same & bit == 0 {
                st.done = false;
            }
            if st.done || le & bit == 0 {
                continue;
            }
            st.done = true;
            if tomb & bit != 0 {
                continue;
            }
            set_bit(m, base + l);
            count += 1;
            if count == max {
                return Ok((*m, count));
            }
        }
    }
    Ok((*m, count))
}

/// Bit `l` set when entry `base + l` (`l < lanes`) has `seq <= snapshot`.
/// `Corruption` when a delta is above `seq_max - seq_base`.
#[inline]
fn seq_le_mask(
    v: &KeyView<'_>,
    base: usize,
    lanes: usize,
    snapshot: Seq,
    span: u64,
) -> Result<u32> {
    if v.seq_max <= snapshot {
        // Every delta is checked anyway, so a bad one is never accepted.
        return check_deltas(v, base, lanes, span).map(|()| lane_mask(0, lanes));
    }
    if v.seq_base > snapshot {
        return check_deltas(v, base, lanes, span).map(|()| 0);
    }
    let thr = snapshot - v.seq_base;
    let w = v.seq_w;
    let at = v.seq_off + base * w;
    let col = &v.b[at..at + lanes * w];
    let (mut le, mut over) = (0u32, 0u32);
    match w {
        1 => {
            for (l, &d) in col.iter().enumerate() {
                le |= u32::from(u64::from(d) <= thr) << l;
                over |= u32::from(u64::from(d) > span) << l;
            }
        }
        2 => {
            for (l, c) in col.as_chunks::<2>().0.iter().enumerate() {
                let d = u64::from(u16::from_le_bytes(*c));
                le |= u32::from(d <= thr) << l;
                over |= u32::from(d > span) << l;
            }
        }
        4 => {
            for (l, c) in col.as_chunks::<4>().0.iter().enumerate() {
                let d = u64::from(u32::from_le_bytes(*c));
                le |= u32::from(d <= thr) << l;
                over |= u32::from(d > span) << l;
            }
        }
        8 => {
            for (l, c) in col.as_chunks::<8>().0.iter().enumerate() {
                let d = u64::from_le_bytes(*c);
                le |= u32::from(d <= thr) << l;
                over |= u32::from(d > span) << l;
            }
        }
        // `w == 0` means `seq_max == seq_base`: one of the cases above.
        _ => return Err(corrupt("seq width")),
    }
    if over != 0 {
        return Err(corrupt("seq delta above seq_max"));
    }
    Ok(le)
}

fn check_deltas(v: &KeyView<'_>, base: usize, lanes: usize, span: u64) -> Result<()> {
    for i in base..base + lanes {
        if v.seq_delta(i) > span {
            return Err(corrupt("seq delta above seq_max"));
        }
    }
    Ok(())
}

/// A range scan: the first `spec.limit` visible entries with user key
/// `>= spec.start` at `spec.snapshot`, those passing `spec.filter` written
/// to `out` with their values copied back to back ([`ScanOut::entry`]).
/// [`scan_lent`] plus one copy of each value.
pub fn scan<S: Src>(
    src: &mut S,
    idx: &FastIndex,
    spec: &ScanSpec<'_>,
    k: &Kernels,
    sc: &mut Scratch,
    out: &mut ScanOut,
) -> Result<ScanStats> {
    let stats = scan_lent(src, idx, spec, k, sc, out)?;
    let mut vals = std::mem::take(&mut out.vals);
    let mut vends = std::mem::take(&mut out.vends);
    for i in 0..out.refs.len() {
        vals.extend_from_slice(out.value(&*src, i)?);
        vends.push(vals.len() as u32);
    }
    out.vals = vals;
    out.vends = vends;
    Ok(stats)
}

/// A range scan that lends its values: as [`scan`], but each value is a
/// [`VRef`] into the resident page that holds it ([`ScanOut::value`]),
/// valid until `src`'s next operation. Only a value that crosses a page
/// boundary, or a large value, is copied (into `out.spill`).
///
/// The scan seeks with the fence and [`KeyView::lower_bound`], then works
/// in batches of key pages: it plans the key pages the remaining entries
/// span from the index's entry counts, makes them resident, decides on the
/// key pages alone which entries are returned, makes resident exactly the
/// run pages under those values (selective; a reading source applies the
/// whole-run rule) or the whole groups, and only then emits values. A batch
/// that found fewer visible entries than planned (older versions,
/// tombstones) is followed by another.
pub fn scan_lent<S: Src>(
    src: &mut S,
    idx: &FastIndex,
    spec: &ScanSpec<'_>,
    k: &Kernels,
    sc: &mut Scratch,
    out: &mut ScanOut,
) -> Result<ScanStats> {
    out.clear();
    src.begin();
    let mut stats = ScanStats::default();
    let g = idx.key_pages();
    if g == 0 || spec.limit == 0 {
        return Ok(stats);
    }
    let whole = spec.fetch == Fetch::WholeGroup;

    // Seek.
    let mut ord = idx.locate(spec.start, k);
    src.want_key(idx, ord, whole)?;
    let mut from = src.view(idx, ord)?.lower_bound(spec.start, k)?;
    if from >= idx.count(ord) {
        ord += 1;
        from = 0;
    }

    let mut remaining = spec.limit;
    let mut st = VisState::default();
    while remaining > 0 && ord < g {
        // Plan: the key pages the remaining entries span if all are visible.
        let mut end = ord + 1;
        let mut planned = idx.count(ord).saturating_sub(from);
        while planned < remaining && end < g {
            planned += idx.count(end);
            end += 1;
        }
        src.want_keys(idx, ord..end, whole)?;

        // Decide, from the key pages alone.
        sc.sel.clear();
        sc.spans.clear();
        let mut last = ord;
        for o in ord..end {
            last = o;
            let p = idx.page(o).ok_or_else(|| corrupt("key page ordinal"))?;
            let view = src.view(idx, o)?;
            let start = if o == ord { from } else { 0 };
            stats.key_pages += 1;
            let (mask, cnt) = visible(&view, start, remaining, spec.snapshot, &mut st, spec.simd)?;
            remaining -= cnt;
            stats.visible += cnt as u64;
            for (w, &word) in mask.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let i = 64 * w + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let kstart = out.keys.len();
                    view.write_key(i, &mut out.keys)?;
                    if let Some(f) = spec.filter
                        && !f(&out.keys[kstart..])
                    {
                        out.keys.truncate(kstart);
                        continue;
                    }
                    out.kends.push(out.keys.len() as u32);
                    let loc = view.loc(i)?;
                    if let Loc::Run(s, e) = loc {
                        match sc.spans.last_mut() {
                            Some((lp, _, le)) if *lp == p && *le == s => *le = e,
                            _ => sc.spans.push((p, s, e)),
                        }
                    }
                    sc.sel.push(Sel { ord: o, loc });
                }
            }
            if remaining == 0 {
                break;
            }
        }

        // Fetch, then emit the values.
        if whole {
            // `want_keys(.., true)` made every run of the batch resident.
            for o in ord..=last {
                stats.run_pages += u64::from(idx.run(o));
            }
        } else {
            src.want_values(idx, &sc.spans, true)?;
            stats.run_pages += span_pages(&sc.spans);
        }
        for s in &sc.sel {
            if let Loc::Large { first_page, len } = s.loc {
                let (first, count) = large_extent(idx, first_page, len)?;
                src.want_pages(idx, first, count)?;
            }
        }
        stats.spilled += emit_values(&*src, idx, sc, out)?;
        stats.returned += sc.sel.len() as u64;
        ord = last + 1;
        from = 0;
    }
    Ok(stats)
}

/// Run pages under `spans` (each span's pages counted once; spans of one
/// group are disjoint and ordered, so only a shared boundary page repeats).
fn span_pages(spans: &[(u32, u32, u32)]) -> u64 {
    let mut total = 0u64;
    let mut prev: Option<(u32, u32)> = None;
    for &(p, s, e) in spans {
        if e <= s {
            continue;
        }
        let (a, b) = (s / PAGE_SIZE as u32, (e - 1) / PAGE_SIZE as u32);
        let mut pages = u64::from(b - a + 1);
        if prev == Some((p, a)) {
            pages -= 1;
        }
        total += pages;
        prev = Some((p, b));
    }
    total
}

/// Emits the selected entries' values as [`VRef`]s: a value inside one
/// page is lent; a run value crossing a page boundary and a large value are
/// copied into the spill. Returns the number copied.
#[inline(never)]
fn emit_values<S: Src>(src: &S, idx: &FastIndex, sc: &Scratch, out: &mut ScanOut) -> Result<u64> {
    let mut spilled = 0u64;
    for s in &sc.sel {
        let p = idx.page(s.ord).ok_or_else(|| corrupt("key page ordinal"))?;
        let r = match s.loc {
            Loc::Empty => VRef::Spill {
                at: out.spill.len() as u32,
                len: 0,
            },
            // `loc` checked `a <= b <= PAYLOAD_END`, so both fit a u16.
            Loc::Inline(a, b) => VRef::Page {
                p,
                at: a as u16,
                len: (b - a) as u16,
            },
            Loc::Run(a, b) => {
                let at = a as usize % PAGE_SIZE;
                let len = (b - a) as usize;
                if at + len <= PAGE_SIZE {
                    VRef::Page {
                        p: p + 1 + a / PAGE_SIZE as u32,
                        at: at as u16,
                        len: len as u16,
                    }
                } else {
                    spilled += 1;
                    let start = out.spill.len();
                    copy_run(src, p, a, b, &mut out.spill)?;
                    VRef::Spill {
                        at: start as u32,
                        len: (out.spill.len() - start) as u32,
                    }
                }
            }
            Loc::Large { first_page, len } => {
                // Large values are rare; they are copied one by one.
                spilled += 1;
                let (first, _) = large_extent(idx, first_page, len)?;
                let start = out.spill.len();
                copy_pages(src, first, len as usize, &mut out.spill)?;
                VRef::Spill {
                    at: start as u32,
                    len: (out.spill.len() - start) as u32,
                }
            }
        };
        out.refs.push(r);
    }
    Ok(spilled)
}
