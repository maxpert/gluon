//! The in-place page reader: [`IndexPageView`] checks an index page and reads it
//! where it lies, with the kernels of one SIMD level.
//!
//! The rules run in an order that lets the kernels carry the column work:
//!
//! 1. the trailer, with the checksum by K1 at 4,088 bytes;
//! 2. the header, the derived section offsets and the zero gaps (each gap
//!    checked with `mismatch` against a zero page), `cp_len`, `prefix16`;
//! 3. **K4** (`validate_groups`): `kinds` bytes, short heads, `kend` order and
//!    bounds, seq deltas and their `SAME_KEY` descents, seq bounds, unused
//!    lanes, reserved bytes and hints, for every entry at once;
//! 4. **K16** (`order_heads`): the key order on the head column, 16 entries at
//!    a time, `SAME_KEY` on every strict rise, and the mask of entries whose
//!    head ties the previous one;
//! 5. **K17** (`value_rules`): `vend` as column compares; then `SAME_KEY` on entry 0
//!    and `cp_len` maximal;
//! 6. one pass over the entries for the rules that need the key: its length and,
//!    only where K16 found a head tie, its order against the previous key (valid
//!    counts, then the suffixes by `mismatch`, in place).
//!
//! Every rejection is `Error::Corruption`, or `UnsupportedVersion` for a page of
//! another version; nothing is allocated, and every index is checked before use,
//! so a kernel that accepted a bad page could not make this code panic.
//!
//! Search (K2): `rank16` on the hint line and on the groups gives the head tie run
//! of the needle; a binary search by full key follows inside it.

use std::cmp::Ordering;

use gluon_simd::Kernels;
use gluon_simd::page::{GroupCheck, ValueCheck};

use crate::coding::{get_u16, get_u32, get_u64};
use crate::error::{Error, Result};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq, head};
use crate::table_base::pages::{PAGE_SIZE, PAYLOAD_END, PageBuf, count_check, zero};

use super::index::{KIND_INDEX_PAGE, PAGE_TYPE_INDEX};
use super::layout::*;
use super::{INDEX_VALUE_MAX, MAX_ENTRIES, PageEntry};

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("GB2: {}", msg.into()))
}

/// `Less`/`Equal`/`Greater` of `a` against `b`, bytewise, via `mismatch`.
#[inline]
fn cmp_bytes(k: &Kernels, a: &[u8], b: &[u8]) -> Ordering {
    let m = k.mismatch(a, b);
    match (a.get(m), b.get(m)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => a.len().cmp(&b.len()),
    }
}

/// A user key where a page holds it, in its three parts (the page
/// prefix, the head's valid bytes, the suffix). A
/// shell's walk compares the separators of two pages through these, with no
/// copy of either key.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyRef<'a> {
    prefix: &'a [u8],
    head: [u8; 4],
    /// The head's valid bytes, `0..=4`.
    valid: u8,
    suffix: &'a [u8],
}

impl<'a> KeyRef<'a> {
    /// The key's three parts, in order.
    #[inline]
    fn parts(&self) -> [&[u8]; 3] {
        [
            self.prefix,
            self.head.get(..usize::from(self.valid)).unwrap_or(&[]),
            self.suffix,
        ]
    }

    /// The key's length in bytes.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.prefix.len() + usize::from(self.valid) + self.suffix.len()
    }

    /// Order of this key against `other`, bytewise (as the keys' bytes
    /// whole would compare), in place.
    #[inline]
    pub(crate) fn cmp_with(&self, other: &KeyRef<'_>, k: &Kernels) -> Ordering {
        cmp_parts(k, self.parts(), other.parts())
    }

    /// Whether this key equals `other`.
    #[inline]
    pub(crate) fn eq_with(&self, other: &KeyRef<'_>, k: &Kernels) -> bool {
        self.len() == other.len() && self.cmp_with(other, k) == Ordering::Equal
    }
}

/// Order of the concatenation of `a`'s parts against `b`'s, bytewise: the
/// overlap of the current parts at a time, by `mismatch` when it is 16
/// bytes or more, else byte by byte.
fn cmp_parts(k: &Kernels, a: [&[u8]; 3], b: [&[u8]; 3]) -> Ordering {
    let (mut ai, mut bi) = (0usize, 0usize);
    let (mut x, mut y): (&[u8], &[u8]) = (a[0], b[0]);
    loop {
        while x.is_empty() && ai + 1 < a.len() {
            ai += 1;
            x = a[ai];
        }
        while y.is_empty() && bi + 1 < b.len() {
            bi += 1;
            y = b[bi];
        }
        if x.is_empty() || y.is_empty() {
            // A key that ended first is a prefix of the other.
            return (!x.is_empty()).cmp(&!y.is_empty());
        }
        let n = x.len().min(y.len());
        let (xs, xr) = x.split_at(n);
        let (ys, yr) = y.split_at(n);
        let m = if n >= 16 {
            k.mismatch(xs, ys)
        } else {
            xs.iter().zip(ys).take_while(|(p, q)| p == q).count()
        };
        if let (Some(p), Some(q)) = (xs.get(m), ys.get(m)) {
            return p.cmp(q);
        }
        x = xr;
        y = yr;
    }
}

/// The needle's view after the page prefix: its head, valid-byte count and
/// the bytes past the head.
#[derive(Clone, Copy)]
struct Needle<'k> {
    head: i32,
    valid: usize,
    suffix: &'k [u8],
}

/// A view's layout, kept apart from its bytes (a cached page keeps it beside its
/// bytes, so a hit derives nothing). Every offset and length of a page fits a
/// `u16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewMeta {
    seq_base: Seq,
    page_no: u32,
    flags: u16,
    n: u16,
    cp: u16,
    seq_off: u16,
    vend_off: u16,
    kheap_off: u16,
    kheap_len: u16,
    vheap_off: u16,
    seq_w: u8,
}

impl ViewMeta {
    #[inline]
    fn pack(l: &Layout) -> ViewMeta {
        // Every field is bounded by the page (offsets < 4,096, n ≤ 256, seq_w ≤
        // 8) on any view `check` made.
        let w = |x: usize| x.min(usize::from(u16::MAX)) as u16;
        ViewMeta {
            seq_base: l.seq_base,
            page_no: l.page_no,
            flags: l.flags,
            n: w(l.n),
            cp: w(l.cp),
            seq_off: w(l.seq_off),
            vend_off: w(l.vend_off),
            kheap_off: w(l.kheap_off),
            kheap_len: w(l.kheap_len),
            vheap_off: w(l.vheap_off),
            seq_w: l.seq_w.min(8) as u8,
        }
    }

    #[inline]
    fn unpack(&self) -> Layout {
        Layout {
            page_no: self.page_no,
            flags: self.flags,
            n: usize::from(self.n),
            cp: usize::from(self.cp),
            seq_w: usize::from(self.seq_w),
            seq_off: usize::from(self.seq_off),
            vend_off: usize::from(self.vend_off),
            kheap_off: usize::from(self.kheap_off),
            kheap_len: usize::from(self.kheap_len),
            vheap_off: usize::from(self.vheap_off),
            seq_base: self.seq_base,
        }
    }
}

/// The numbers of a checked page that its readers use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    page_no: u32,
    flags: u16,
    n: usize,
    cp: usize,
    seq_w: usize,
    seq_off: usize,
    vend_off: usize,
    kheap_off: usize,
    kheap_len: usize,
    vheap_off: usize,
    seq_base: Seq,
}

/// Every rule of an index page at `level` of the object `(object_id, seed)`; the
/// layout of an accepted page.
fn check(
    page: &PageBuf,
    page_no: u32,
    level: u8,
    object_id: u64,
    seed: u64,
    k: &'static Kernels,
) -> Result<Layout> {
    count_check();
    let b = page;
    let at = |msg: &str| corrupt(format!("index page at {page_no}: {msg}"));

    // The trailer, the checksum by K1.
    let Some(sealed) = b.first_chunk::<T_CHECKSUM>() else {
        return Err(at("short page"));
    };
    if k.xxh3_4088(sealed, seed) != get_u64(b, T_CHECKSUM) {
        return Err(at("checksum mismatch"));
    }
    if get_u64(b, T_OBJECT_ID) != object_id {
        return Err(at("wrong object_id"));
    }
    if get_u32(b, T_PAGE_NO) != page_no {
        return Err(at("wrong page_no"));
    }
    if b[T_PAGE_TYPE] != PAGE_TYPE_INDEX {
        return Err(at("wrong page_type"));
    }
    // Before every other rule of the page.
    if is_newer(b) {
        return Err(newer_error(b));
    }
    if b[T_CODEC] != 0 || get_u16(b, T_RESERVED) != 0 {
        return Err(at("codec or reserved non-zero"));
    }

    // The header.
    if b[H_LAYOUT] != LAYOUT_GB2 || b[H_KIND] != KIND_INDEX_PAGE {
        return Err(at("layout is not 0x02 or the kind byte is wrong"));
    }
    let flags = get_u16(b, H_FLAGS);
    if flags & !FLAGS_KNOWN != 0 {
        return Err(at("flag bits of no index page"));
    }
    let n = usize::from(get_u16(b, H_N));
    if n == 0 || n > MAX_ENTRIES {
        return Err(at("n outside 1..=256"));
    }
    let cp = usize::from(get_u16(b, H_CP_LEN));
    let seq_w = usize::from(b[H_SEQ_W]);
    if !matches!(seq_w, 0 | 1 | 2 | 4 | 8) {
        return Err(at("seq_w not in {0, 1, 2, 4, 8}"));
    }
    // `aux` names the children: the caller bounds it.
    if b[H_ILEVEL] != level {
        return Err(at("ilevel is not the expected level"));
    }
    let kheap_len = usize::from(get_u16(b, H_KHEAP_LEN));
    let vheap_len = usize::from(get_u16(b, H_VHEAP_LEN));
    if !zero(k, &b[H_RESERVED_16..H_SEQ_BASE]) || !zero(k, &b[H_RESERVED_2C..H_PREFIX16]) {
        return Err(at("reserved header bytes non-zero"));
    }
    let seq_base = get_u64(b, H_SEQ_BASE);
    let seq_max = get_u64(b, H_SEQ_MAX);
    if seq_base > seq_max || seq_max > MAX_SEQ {
        return Err(at("seq_base > seq_max or seq_max > MAX_SEQ"));
    }
    let span = seq_max - seq_base;
    if seq_w != seq_width(span) {
        return Err(at("seq_w is not the smallest width for seq_max - seq_base"));
    }

    // Section offsets: exactly the derived ones, inside the payload, with
    // zeros between and after them.
    let s = Sections::derive(n, seq_w, kheap_len, vheap_len);
    if !s.fits() {
        return Err(at("sections pass 0xFE8"));
    }
    for (field, want) in [
        (H_SEQ_OFF, s.seq_off),
        (H_VEND_OFF, s.vend_off),
        (H_KHEAP_OFF, s.kheap_off),
        (H_VHEAP_OFF, s.vheap_off),
    ] {
        if usize::from(get_u16(b, field)) != want {
            return Err(at("a section offset is not the derived one"));
        }
    }
    for (from, to) in s.gaps() {
        if from < to && !zero(k, &b[from..to]) {
            return Err(at("non-zero byte between sections"));
        }
    }
    if cp > kheap_len || cp > MAX_KEY_LEN {
        return Err(at("cp_len above kheap_len or 1,024"));
    }
    let kheap = &b[s.kheap_off..s.kheap_end];
    let prefix = &kheap[..cp];
    let p16 = cp.min(16);
    if b[H_PREFIX16..H_PREFIX16 + p16] != prefix[..p16]
        || !zero(k, &b[H_PREFIX16 + p16..H_PREFIX16 + 16])
    {
        return Err(at("prefix16 is not the first min(cp_len, 16) prefix bytes"));
    }

    // K4: the column rules of every entry, the unused lanes, the reserved bytes
    // and the hints.
    // Every value here was bounded above, so each fits its field.
    let gc = GroupCheck {
        n: n as u16,
        cp_len: cp as u16,
        kheap_len: kheap_len as u16,
        seq_off: s.seq_off as u16,
        seq_w: seq_w as u8,
        seq_span: span,
    };
    if !k.validate_groups(b, &gc) {
        return Err(at(
            "the hint line, groups or seq column break a column rule",
        ));
    }

    // K16: the key order on the head column, 16 entries at a time; the
    // entries whose head ties the previous one are ordered below.
    let order = k.order_heads(b, n);
    if !order.ok {
        return Err(at("out of internal order, or SAME_KEY wrong"));
    }
    // K17: `vend`. Every offset and length here was bounded by the page above. At
    // level 0 the table's reader checks that each value has exactly 5 bytes, and
    // what they say.
    let limit = if level == 0 {
        INDEX_VALUE_MAX as u16
    } else {
        0
    };
    let vc = ValueCheck {
        n: n as u16,
        vend_off: s.vend_off as u16,
        vheap_len: vheap_len as u16,
        limit,
    };
    if !k.value_rules(b, &vc) {
        return Err(at("a vend or value rule is broken"));
    }
    // SAME_KEY on entry 0 is CONT_PREV (the seq descent of a SAME_KEY
    // entry is K4's).
    if (b[GROUPS_OFF + G_KINDS] & SAME_KEY != 0) != (flags & FLAG_CONT_PREV != 0) {
        return Err(at("entry 0: SAME_KEY disagrees with CONT_PREV"));
    }
    // `cp_len` is the common prefix of the first and the last key: both
    // start with the prefix, so their rests must differ at their first byte
    // or one of them must be empty.
    let rest0 = |i: usize| {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let valid = 4usize.saturating_sub(usize::from((b[go + G_KINDS + li] >> 3) & 0x07));
        (valid > 0).then(|| head_key_bytes(stored_at(b, go + 4 * li))[0])
    };
    if let (Some(f), Some(l)) = (rest0(0), rest0(n - 1))
        && f == l
    {
        return Err(at(
            "cp_len is not the common prefix of the first and last key",
        ));
    }

    // The keys: each one's length, and the order of the tied entries.
    let mut kprev = cp;
    // The previous entry's valid head bytes and the start of its suffix.
    let (mut pvalid, mut pstart) = (0usize, cp);
    for i in 0..n {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let kb = b[go + G_KINDS + li];
        // K4 bounded the head-count field by 4.
        let valid = 4usize.saturating_sub(usize::from((kb >> 3) & 0x07));
        let kend = usize::from(get_u16(b, go + G_KEND + 2 * li));
        let Some(suffix) = kheap.get(kprev..kend) else {
            return Err(at(&format!(
                "entry {i}: kend decreases or passes the key heap"
            )));
        };
        if cp + valid + suffix.len() > MAX_KEY_LEN {
            return Err(at(&format!("entry {i}: key above 1,024 bytes")));
        }
        if (order.ties[i / 64] >> (i % 64)) & 1 == 1 {
            // Heads equal: the valid counts decide, then the suffixes.
            let ord = valid
                .cmp(&pvalid)
                .then_with(|| cmp_bytes(k, suffix, kheap.get(pstart..kprev).unwrap_or(&[])));
            let ok = match ord {
                Ordering::Greater => kb & SAME_KEY == 0,
                Ordering::Equal => kb & SAME_KEY != 0,
                Ordering::Less => false,
            };
            if !ok {
                return Err(at(&format!(
                    "entry {i}: out of internal order, or SAME_KEY wrong"
                )));
            }
        }
        pvalid = valid;
        pstart = kprev;
        kprev = kend;
    }
    if kprev != kheap_len {
        return Err(at("key suffixes do not fill the key heap"));
    }

    Ok(Layout {
        page_no,
        flags,
        n,
        cp,
        seq_w,
        seq_off: s.seq_off,
        vend_off: s.vend_off,
        kheap_off: s.kheap_off,
        kheap_len,
        vheap_off: s.vheap_off,
        seq_base,
    })
}

// K4, K16 and K17 (and the shared group helpers) hard-code the `kinds`
// byte, the column positions and the page bounds; `gluon-simd` pins its
// constants to those values, and these pin the layout to its constants.
const _: () = {
    use gluon_simd::page as simd;
    assert!(simd::SAME_KEY == SAME_KEY);
    // The head-count field: this file reads it as
    // `(kinds >> 3) & 0x07`.
    assert!(simd::KINDS_HC_SHIFT == 3 && simd::KINDS_HC == 0x07 << 3);
    assert!(simd::HINTS_OFF == HINTS_OFF);
    assert!(simd::GROUPS_OFF == GROUPS_OFF);
    assert!(simd::GROUP_SIZE == GROUP_SIZE);
    assert!(simd::G_RESERVED == G_RESERVED);
    assert!(simd::G_KEND == G_KEND);
    assert!(simd::G_KINDS == G_KINDS);
    assert!(simd::PAYLOAD_END == PAYLOAD_END);
    assert!(simd::MAX_ENTRIES == MAX_ENTRIES);
    assert!(simd::PAGE_LEN == PAGE_SIZE);
    assert!(u32::from_le_bytes(simd::HEAD_PAD_BYTES) == u32::from_le_bytes(HEAD_PAD_BYTES));
};

/// The 4 stored head bytes at `at`.
#[inline(always)]
fn stored_at(b: &PageBuf, at: usize) -> [u8; 4] {
    match b.get(at..).and_then(|s| s.first_chunk::<4>()) {
        Some(h) => *h,
        None => [0; 4],
    }
}

/// An index page read in place, through the kernels it was checked with; results
/// never depend on the level.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexPageView<'a> {
    page: &'a PageBuf,
    kernels: &'static Kernels,
    l: Layout,
}

impl<'a> IndexPageView<'a> {
    /// Checks `page` as an index page at `level` of the object `(object_id,
    /// seed)`, and returns a view of it. `aux` is not bounded here.
    pub(crate) fn parse(
        page: &'a PageBuf,
        page_no: u32,
        level: u8,
        object_id: u64,
        seed: u64,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let l = check(page, page_no, level, object_id, seed, kernels)?;
        Ok(IndexPageView { page, kernels, l })
    }

    /// Entry `i` decoded into `out`. `out.key` keeps its allocation, so a caller that
    /// reuses one [`PageEntry`] allocates nothing once its key buffer has
    /// grown to the longest key (at most 1,024 bytes).
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub(crate) fn entry_into(&self, i: usize, out: &mut PageEntry) {
        assert!(i < self.l.n, "entry {i} of a {}-entry page", self.l.n);
        self.key_into(i, &mut out.key);
        out.seq = self.seq(i);
    }

    /// Entry `i`'s user key into `key` (cleared first), keeping its
    /// allocation. `i < len()`.
    pub(crate) fn key_into(&self, i: usize, key: &mut Vec<u8>) {
        let valid = self.valid(i);
        let hb = head_key_bytes(self.stored_head(i));
        key.clear();
        key.extend_from_slice(self.prefix());
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(self.suffix(i));
    }

    /// The value heap's bytes: on index level 0, the values of all entries in
    /// order, 5 bytes each.
    pub(crate) fn vheap(&self) -> &'a [u8] {
        let p: &'a PageBuf = self.page;
        let end = if self.l.n == 0 {
            self.l.vheap_off
        } else {
            self.l.vheap_off + self.vend(self.l.n - 1)
        };
        p.get(self.l.vheap_off..end).unwrap_or(&[])
    }

    /// The layout this view reads by, to rebuild the view later over the
    /// same bytes ([`IndexPageView::attach`]) without deriving it again.
    #[inline]
    pub(crate) fn detach(&self) -> ViewMeta {
        ViewMeta::pack(&self.l)
    }

    /// A view over `page` with the layout `meta` that a view of the same
    /// bytes gave ([`IndexPageView::detach`]): no header read, no derive.
    #[inline]
    pub(crate) fn attach(page: &'a PageBuf, kernels: &'static Kernels, meta: ViewMeta) -> Self {
        IndexPageView {
            page,
            kernels,
            l: meta.unpack(),
        }
    }

    /// `CONT_PREV`: entry 0 continues the previous page's last user key.
    pub(crate) fn cont_prev(&self) -> bool {
        self.l.flags & FLAG_CONT_PREV != 0
    }

    /// `CONT_NEXT`: the last user key continues on the next page.
    pub(crate) fn cont_next(&self) -> bool {
        self.l.flags & FLAG_CONT_NEXT != 0
    }

    /// The header's `aux`: the first child.
    pub(crate) fn aux(&self) -> u32 {
        get_u32(self.page, H_AUX)
    }

    /// Entry `i`'s sequence number. `i < len()`.
    pub(crate) fn seq_at(&self, i: usize) -> Seq {
        self.seq(i)
    }

    /// The value of entry `i`: 5 bytes on index level 0, none above it.
    /// `i < len()`.
    pub(crate) fn slot(&self, i: usize) -> &'a [u8] {
        let start = if i == 0 { 0 } else { self.vend(i - 1) };
        let p: &'a PageBuf = self.page;
        p.get(self.l.vheap_off + start..self.l.vheap_off + self.vend(i))
            .unwrap_or(&[])
    }

    /// Order of entry `i`'s user key against `key`, by the kernels, in
    /// place. `i < len()`.
    pub(crate) fn cmp_key(&self, i: usize, key: &[u8]) -> Ordering {
        match self.needle(key) {
            // `key` sorts before every entry: entry i is greater.
            Err(Ordering::Less) => Ordering::Greater,
            Err(_) => Ordering::Less,
            Ok(nd) => self
                .head_of(i)
                .cmp(&nd.head)
                .then_with(|| self.cmp_tied(i, &nd)),
        }
    }

    /// Whether entry `i` is `(key, seq)`. `i < len()`.
    pub(crate) fn entry_is(&self, i: usize, key: &[u8], seq: Seq) -> bool {
        self.seq(i) == seq && self.cmp_key(i, key) == Ordering::Equal
    }

    /// Entry `i`'s user key in place, in its parts. `i < len()`.
    #[inline]
    pub(crate) fn key_ref(&self, i: usize) -> KeyRef<'a> {
        let valid = self.valid(i);
        KeyRef {
            prefix: self.prefix(),
            head: head_key_bytes(self.stored_head(i)),
            // At most 4.
            valid: valid as u8,
            suffix: self.suffix(i),
        }
    }

    /// **K2 in internal order**: the index of the first entry whose `(user
    /// key, seq)` is at or after `(key, snapshot)` (key ascending, seq
    /// descending), or `len()`. Index separators are searched this way.
    /// The needle is split once, for the seek and the tie walk.
    pub(crate) fn seek_internal(&self, key: &[u8], snapshot: Seq) -> usize {
        let nd = match self.needle(key) {
            Ok(nd) => nd,
            Err(Ordering::Less) => return 0,
            Err(_) => return self.l.n,
        };
        let mut i = self.seek_needle(&nd);
        while i < self.l.n && self.seq(i) > snapshot && self.key_equals(i, &nd) {
            i += 1;
        }
        i
    }

    /// Entries, `1..=256`.
    pub(crate) fn len(&self) -> usize {
        self.l.n
    }

    /// Always false for a parsed page.
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Its logical page.
    pub(crate) fn page_no(&self) -> u32 {
        self.l.page_no
    }

    fn group_off(i: usize) -> usize {
        GROUPS_OFF + GROUP_SIZE * (i / 16)
    }

    fn kinds_byte(&self, i: usize) -> u8 {
        self.page[Self::group_off(i) + G_KINDS + i % 16]
    }

    fn valid(&self, i: usize) -> usize {
        4usize.saturating_sub(usize::from((self.kinds_byte(i) >> 3) & 0x07))
    }

    fn kend(&self, i: usize) -> usize {
        usize::from(get_u16(
            self.page,
            Self::group_off(i) + G_KEND + 2 * (i % 16),
        ))
    }

    fn kheap(&self) -> &'a [u8] {
        let p: &'a PageBuf = self.page;
        p.get(self.l.kheap_off..self.l.kheap_off + self.l.kheap_len)
            .unwrap_or(&[])
    }

    fn prefix(&self) -> &'a [u8] {
        self.kheap().get(..self.l.cp).unwrap_or(&[])
    }

    /// Key bytes of entry `i` past its head.
    fn suffix(&self, i: usize) -> &'a [u8] {
        let start = if i == 0 { self.l.cp } else { self.kend(i - 1) };
        self.kheap().get(start..self.kend(i)).unwrap_or(&[])
    }

    fn stored_head(&self, i: usize) -> [u8; 4] {
        let at = Self::group_off(i) + 4 * (i % 16);
        [
            self.page[at],
            self.page[at + 1],
            self.page[at + 2],
            self.page[at + 3],
        ]
    }

    fn head_of(&self, i: usize) -> i32 {
        i32::from_le_bytes(self.stored_head(i))
    }

    fn seq(&self, i: usize) -> Seq {
        let w = self.l.seq_w;
        if w == 0 {
            return self.l.seq_base;
        }
        let at = self.l.seq_off + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&self.page[at..at + w]);
        // `check` bounded every delta by seq_max − seq_base.
        self.l.seq_base.saturating_add(u64::from_le_bytes(d))
    }

    /// `vend[i]`.
    fn vend(&self, i: usize) -> usize {
        usize::from(get_u16(self.page, self.l.vend_off + 2 * i))
    }

    /// Splits `key` against the page prefix. `Err(ord)` when `key` does not
    /// start with the prefix: `Less` if it sorts before every entry,
    /// `Greater` if after.
    fn needle<'k>(&self, key: &'k [u8]) -> std::result::Result<Needle<'k>, Ordering> {
        let p = self.prefix();
        let m = self.kernels.mismatch(key, p);
        if m < p.len() {
            return Err(match key.get(m) {
                Some(&c) if c > p[m] => Ordering::Greater,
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

    /// Order of entry `i` against the needle, given that their heads are
    /// equal: the valid-byte counts decide first (a shorter rest is a prefix
    /// of the longer one), then the suffixes.
    fn cmp_tied(&self, i: usize, nd: &Needle<'_>) -> Ordering {
        self.valid(i)
            .cmp(&nd.valid)
            .then_with(|| cmp_bytes(self.kernels, self.suffix(i), nd.suffix))
    }

    fn key_equals(&self, i: usize, nd: &Needle<'_>) -> bool {
        self.head_of(i) == nd.head && self.cmp_tied(i, nd) == Ordering::Equal
    }

    fn hints(&self) -> &'a [u8; 64] {
        let p: &'a PageBuf = self.page;
        match p[HINTS_OFF..].first_chunk::<64>() {
            Some(h) => h,
            None => &[0u8; 64],
        }
    }

    fn heads(&self, grp: usize) -> &'a [u8; 64] {
        let p: &'a PageBuf = self.page;
        match p[GROUPS_OFF + GROUP_SIZE * grp..].first_chunk::<64>() {
            Some(h) => h,
            None => &[0u8; 64],
        }
    }

    fn groups(&self) -> usize {
        self.l.n.div_ceil(16)
    }

    /// First group whose hint is `>= h`, or `None` past the last group.
    fn first_group(&self, h: i32) -> Option<usize> {
        let (lt, _) = self.kernels.rank16_i32(self.hints(), h);
        let grp = lt as usize;
        (grp < self.groups()).then_some(grp)
    }

    /// Entries `lo..hi` whose head equals `h`; everything before `lo` has a
    /// smaller head and everything from `hi` a larger one. The run may cross
    /// group boundaries; positions are clamped to `n`, which removes padding
    /// lanes when `h` equals the pad head.
    fn tie_run(&self, h: i32) -> (usize, usize) {
        let n = self.l.n;
        let Some(mut grp) = self.first_group(h) else {
            return (n, n);
        };
        let (lt, mut le) = self.kernels.rank16_i32(self.heads(grp), h);
        let lo = (16 * grp + lt as usize).min(n);
        let mut hi = (16 * grp + le as usize).min(n);
        while le == 16 && grp + 1 < self.groups() {
            grp += 1;
            le = self.kernels.rank16_i32(self.heads(grp), h).1;
            hi = (16 * grp + le as usize).min(n);
        }
        (lo, hi.max(lo))
    }

    /// The first entry whose user key is not below the needle.
    #[inline]
    fn seek_needle(&self, nd: &Needle<'_>) -> usize {
        let (mut lo, mut hi) = self.tie_run(nd.head);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_tied(mid, nd) == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}
